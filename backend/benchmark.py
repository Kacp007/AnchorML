"""
Benchmark
Measures performance of the major subsystems: hashing, blockchain
transactions (latency + gas), AI inference, and the full end-to-end pipeline.
Also records the hardware/software environment so results are reproducible.
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import Config
from core.hashing import sha256_bytes, sha256_text
from core.stats import summarize

# Name of the single, network-less file written before results were
# namespaced per network (still read on the local network).
LEGACY_GENERAL_BENCHMARK_FILE = "general_latest.json"

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    name: str
    iterations: int
    times_ms: List[float]
    gas_used: List[int] = field(default_factory=list)
    tx_cost_wei: List[int] = field(default_factory=list)
    extra: Dict = field(default_factory=dict)

    @property
    def _times(self) -> Dict[str, Optional[float]]:
        return summarize(self.times_ms)

    @property
    def avg_ms(self) -> float:
        return self._times["mean"] or 0.0

    @property
    def median_ms(self) -> float:
        return self._times["median"] or 0.0

    @property
    def p95_ms(self) -> float:
        return self._times["p95"] or 0.0

    @property
    def p99_ms(self) -> float:
        return self._times["p99"] or 0.0

    @property
    def min_ms(self) -> float:
        return self._times["min"] or 0.0

    @property
    def max_ms(self) -> float:
        return self._times["max"] or 0.0

    @property
    def total_s(self) -> float:
        return sum(self.times_ms) / 1000.0

    @property
    def avg_gas(self) -> float:
        return summarize(self.gas_used)["mean"] or 0.0

    @property
    def avg_cost_gwei(self) -> float:
        mean = summarize(self.tx_cost_wei)["mean"]
        return mean / 1e9 if mean is not None else 0.0

    def as_dict(self) -> Dict:
        data = {
            "name": self.name,
            "iterations": self.iterations,
            "avg_ms": round(self.avg_ms, 3),
            "median_ms": round(self.median_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "p99_ms": round(self.p99_ms, 3),
            "min_ms": round(self.min_ms, 3),
            "max_ms": round(self.max_ms, 3),
            "total_s": round(self.total_s, 3),
            **self.extra,
        }
        if self.gas_used:
            data.update({
                "avg_gas": round(self.avg_gas, 1),
                "min_gas": min(self.gas_used),
                "max_gas": max(self.gas_used),
                "avg_cost_gwei": round(self.avg_cost_gwei, 6),
            })
        return data


def _collect_gas(res: Dict[str, Any], gas: List[int], cost: List[int]) -> None:
    receipt = res.get("receipt")
    if receipt is None:
        return
    gas.append(receipt.gas_used)
    if receipt.tx_cost_wei is not None:  # unknown cost is skipped, not zero
        cost.append(receipt.tx_cost_wei)


def capture_hardware() -> Dict:
    """Snapshot of the host used to produce the benchmark numbers."""
    from provenance.schema import capture_environment

    return capture_environment().to_dict()


class Benchmark:
    """Runs repeatable performance benchmarks for each subsystem."""

    def __init__(
        self,
        blockchain_service=None,
        inference_service=None,
        iterations: int = 20,
    ):
        self._bc = blockchain_service
        self._inf = inference_service
        self.iterations = iterations

    # ------------------------------------------------------------------
    # Individual benchmarks
    # ------------------------------------------------------------------

    def bench_hashing(self, file_sizes_kb: Optional[List[int]] = None) -> List[BenchmarkResult]:
        """Measure SHA-256 throughput for various data sizes."""
        if file_sizes_kb is None:
            file_sizes_kb = [1, 10, 100, 1024, 10240]

        results = []
        for size_kb in file_sizes_kb:
            data = os.urandom(size_kb * 1024)
            times = []
            for _ in range(self.iterations):
                t0 = time.perf_counter()
                sha256_bytes(data)
                times.append((time.perf_counter() - t0) * 1000)
            results.append(BenchmarkResult(
                name=f"hash_{size_kb}kb",
                iterations=self.iterations,
                times_ms=times,
                extra={"size_kb": size_kb},
            ))
        return results

    def bench_blockchain_store(self) -> BenchmarkResult:
        """Measure storeRecord latency + gas on InferenceStore."""
        if not self._bc:
            raise RuntimeError("Blockchain service required for this benchmark")

        times, gas, cost = [], [], []
        dummy_in = sha256_text("bench_input")
        dummy_out = sha256_text("bench_output")

        for _ in range(self.iterations):
            t0 = time.perf_counter()
            res = self._bc.store_inference(1, dummy_in, dummy_out)
            times.append((time.perf_counter() - t0) * 1000)
            _collect_gas(res, gas, cost)

        return BenchmarkResult(
            name="blockchain_store",
            iterations=self.iterations,
            times_ms=times,
            gas_used=gas,
            tx_cost_wei=cost,
        )

    def bench_blockchain_register(self) -> BenchmarkResult:
        """Measure registerModel latency + gas on AIModelRegistry."""
        if not self._bc:
            raise RuntimeError("Blockchain service required for this benchmark")

        times, gas, cost = [], [], []
        h = sha256_text("bench_model")
        for i in range(self.iterations):
            t0 = time.perf_counter()
            res = self._bc.register_model(
                model_name=f"bench_{i}",
                model_version="1.0.0",
                model_hash=h,
                dataset_hash=sha256_text("bench_data"),
                training_params="{}",
                accuracy=9000,
                model_type="benchmark",
                description="benchmark",
                provenance_hash=sha256_text("bench_manifest"),
                metadata_uri="bench://manifest",
            )
            times.append((time.perf_counter() - t0) * 1000)
            _collect_gas(res, gas, cost)

        return BenchmarkResult(
            name="blockchain_register",
            iterations=self.iterations,
            times_ms=times,
            gas_used=gas,
            tx_cost_wei=cost,
        )

    def bench_blockchain_read(self) -> BenchmarkResult:
        """Measure getRecord read latency (no gas cost)."""
        if not self._bc:
            raise RuntimeError("Blockchain service required for this benchmark")

        count = self._bc.get_inference_count()
        if count == 0:
            dummy = sha256_text("bench")
            self._bc.store_inference(1, dummy, dummy)

        times = []
        for _ in range(self.iterations):
            t0 = time.perf_counter()
            self._bc.get_inference(1)
            times.append((time.perf_counter() - t0) * 1000)

        return BenchmarkResult(
            name="blockchain_read",
            iterations=self.iterations,
            times_ms=times,
        )

    def bench_inference(self, query: str = "Is this a positive review?") -> BenchmarkResult:
        """Measure AI inference latency (without blockchain store)."""
        if not self._inf:
            raise RuntimeError("Inference service required for this benchmark")

        times = []
        for _ in range(self.iterations):
            t0 = time.perf_counter()
            self._inf.run(query, store_on_chain=False)
            times.append((time.perf_counter() - t0) * 1000)

        return BenchmarkResult(
            name="inference_latency",
            iterations=self.iterations,
            times_ms=times,
        )

    def bench_e2e(self, query: str = "Can I get a loan?") -> BenchmarkResult:
        """Full pipeline: inference -> hash -> blockchain store."""
        if not self._inf or not self._bc:
            raise RuntimeError("Both inference and blockchain services required")

        times = []
        for _ in range(self.iterations):
            t0 = time.perf_counter()
            self._inf.run(query, store_on_chain=True)
            times.append((time.perf_counter() - t0) * 1000)

        return BenchmarkResult(
            name="end_to_end",
            iterations=self.iterations,
            times_ms=times,
        )

    def bench_scalability(self, batch_sizes: Optional[List[int]] = None) -> List[BenchmarkResult]:
        """Store N records in sequence, measuring total time + gas per batch."""
        if not self._bc:
            raise RuntimeError("Blockchain service required for this benchmark")

        if batch_sizes is None:
            batch_sizes = [1, 5, 10, 25, 50]

        dummy_in = sha256_text("scale_in")
        dummy_out = sha256_text("scale_out")

        results = []
        for n in batch_sizes:
            total_gas = 0
            t0 = time.perf_counter()
            for _ in range(n):
                res = self._bc.store_inference(1, dummy_in, dummy_out)
                receipt = res.get("receipt")
                if receipt is not None:
                    total_gas += receipt.gas_used
            total = (time.perf_counter() - t0) * 1000
            results.append(BenchmarkResult(
                name=f"scalability_{n}",
                iterations=n,
                times_ms=[total],
                extra={
                    "batch_size": n,
                    "total_ms": round(total, 3),
                    "total_gas": total_gas,
                },
            ))
        return results

    # ------------------------------------------------------------------
    # Run all
    # ------------------------------------------------------------------

    def run_all(self) -> Dict[str, List[Dict]]:
        """Execute every available benchmark and return a summary dict."""
        summary: Dict[str, List[Dict]] = {"hardware": [capture_hardware()]}

        summary["hashing"] = [r.as_dict() for r in self.bench_hashing()]

        if self._bc:
            summary["blockchain_register"] = [self.bench_blockchain_register().as_dict()]
            summary["blockchain_store"] = [self.bench_blockchain_store().as_dict()]
            summary["blockchain_read"] = [self.bench_blockchain_read().as_dict()]
            summary["scalability"] = [r.as_dict() for r in self.bench_scalability()]

        if self._inf:
            summary["inference"] = [self.bench_inference().as_dict()]

        if self._inf and self._bc:
            summary["end_to_end"] = [self.bench_e2e().as_dict()]

        return summary


def write_general_benchmark_results(results: Dict[str, Any]) -> Path:
    """Persist the latest synthetic suite so Inspect can compare a real run.

    One file per network: a registration is only ever compared with a
    baseline measured on the same chain.
    """
    path = Config.CONTEXT.results.general_benchmark()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1",
        "network": Config.NETWORK,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "hardware": capture_hardware(),
        "results": results,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def read_latest_general_benchmark() -> Optional[Dict[str, Any]]:
    """Return the active network's last saved suite, or ``None`` when missing."""
    results = Config.CONTEXT.results
    for path in (results.general_benchmark(), results.legacy(LEGACY_GENERAL_BENCHMARK_FILE)):
        if path is None or not path.exists():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        return value if isinstance(value, dict) else None
    return None
