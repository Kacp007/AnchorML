"""The synthetic benchmark (``anchor-ml benchmark``).

A quick suite over the main subsystems, run in this order:

1. SHA-256 of random in-memory data (1 KB, 10 KB, 100 KB, 1 MB, 10 MB);
2. ``registerModel``, then ``storeRecord``, then ``getRecord`` on the active
   network;
3. inference latency without a chain write;
4. the end-to-end pipeline: inference, hashing and ``storeRecord``.

Its measurement code is kept as it was before the scenario harness
(``anchor-ml measure``) existed, so new runs stay comparable with results
measured with it earlier. It is not a harness scenario, and its numbers do not
compare with the scenarios' (XI-XIV):

* a transaction time is the whole ``BlockchainService`` call (gas estimation,
  signing, sending and polling for the receipt), timed around the call, not
  the inclusion and finality times :class:`TxProbe` records;
* it runs on the selected network as that chain stands: no warm-up, no EVM
  snapshots, no interleaving.

Results go to ``benchmark-results/<network>/``:

* ``<network>_benchmark_<run>_raw.csv``      one row per iteration
* ``<network>_benchmark_<run>_summary.csv``  one row per benchmark
* ``<network>_benchmark_<run>_run.csv``      the host and the network, one row
* ``<network>_benchmark.csv``                the summary rows of every run
* ``<network>_benchmark_runs.csv``           the run rows of every run
"""

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from anchor_ml.core.csvio import append_csv, write_csv
from anchor_ml.core.hashing import sha256_bytes, sha256_text
from anchor_ml.core.stats import summarize
from anchor_ml.measurement.environment import NETWORK_COLUMNS
from anchor_ml.provenance.schema import EnvironmentInfo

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
    def sd_ms(self) -> float:
        return self._times["sd"] or 0.0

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
            "sd_ms": round(self.sd_ms, 3),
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
    from anchor_ml.provenance.schema import capture_environment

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

    # ------------------------------------------------------------------
    # Run all
    # ------------------------------------------------------------------

    def run_results(self) -> Tuple[Dict, List[Tuple[str, BenchmarkResult]]]:
        """Every available benchmark, in the fixed order: (hardware, [(group, result)])."""
        hardware = capture_hardware()
        results: List[Tuple[str, BenchmarkResult]] = []

        results.extend(("hashing", r) for r in self.bench_hashing())

        if self._bc:
            results.append(("blockchain_register", self.bench_blockchain_register()))
            results.append(("blockchain_store", self.bench_blockchain_store()))
            results.append(("blockchain_read", self.bench_blockchain_read()))

        if self._inf:
            results.append(("inference", self.bench_inference()))

        if self._inf and self._bc:
            results.append(("end_to_end", self.bench_e2e()))

        return hardware, results

    def run_all(self) -> Dict[str, List[Dict]]:
        """Execute every available benchmark and return a summary dict."""
        return summary_dict(*self.run_results())


def summary_dict(hardware: Dict, results: List[Tuple[str, BenchmarkResult]]) -> Dict[str, List[Dict]]:
    """``{"hardware": [...], group: [result dicts]}``, groups in run order."""
    summary: Dict[str, List[Dict]] = {"hardware": [hardware]}
    for group, result in results:
        summary.setdefault(group, []).append(result.as_dict())
    return summary


# ----------------------------------------------------------------------
# CSV output
# ----------------------------------------------------------------------

RESULT_COLUMNS = [
    "group", "name", "iterations", "size_kb", "avg_ms", "sd_ms", "median_ms",
    "p95_ms", "p99_ms", "min_ms", "max_ms", "total_s", "avg_gas", "min_gas",
    "max_gas", "avg_cost_gwei",
]
HARDWARE_COLUMNS = list(EnvironmentInfo.__dataclass_fields__)
SUMMARY_COLUMNS = ["run_id"] + RESULT_COLUMNS
# One row per run: the host and the network, joined to the summary by run_id.
RUN_COLUMNS = ["run_id", "started_at"] + HARDWARE_COLUMNS + NETWORK_COLUMNS
RAW_COLUMNS = ["run_id", "group", "name", "iteration", "size_kb", "time_ms", "gas_used",
               "tx_cost_wei"]


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def raw_rows(run_id: str, results: List[Tuple[str, BenchmarkResult]]) -> List[Dict[str, Any]]:
    """One row per timed iteration.

    Gas and cost are filled only when every iteration has one, so a value
    never lands on the wrong iteration.
    """
    rows = []
    for group, result in results:
        n = len(result.times_ms)
        gas = result.gas_used if len(result.gas_used) == n else []
        cost = result.tx_cost_wei if len(result.tx_cost_wei) == n else []
        for i, time_ms in enumerate(result.times_ms):
            rows.append({
                "run_id": run_id,
                "group": group,
                "name": result.name,
                "iteration": i + 1,
                "size_kb": result.extra.get("size_kb", ""),
                "time_ms": time_ms,
                "gas_used": gas[i] if gas else "",
                "tx_cost_wei": cost[i] if cost else "",
            })
    return rows


def summary_rows(
    run_id: str,
    started_at: str,
    hardware: Dict[str, Any],
    network: Dict[str, Any],
    results: List[Tuple[str, BenchmarkResult]],
) -> List[Dict[str, Any]]:
    """One row per benchmark; the host and the network are in the run file."""
    return [{"run_id": run_id, "group": group, **result.as_dict()} for group, result in results]


def run_row(run_id: str, started_at: str, hardware: Dict[str, Any],
            network: Dict[str, Any]) -> Dict[str, Any]:
    return {**hardware, **network, "run_id": run_id, "started_at": started_at}


def write_results(
    ctx,
    run_id: str,
    started_at: str,
    hardware: Dict[str, Any],
    network: Dict[str, Any],
    results: List[Tuple[str, BenchmarkResult]],
) -> Dict[str, Path]:
    """Write the raw, summary and run CSVs of one run and append to the cumulative files."""
    summary = summary_rows(run_id, started_at, hardware, network, results)
    run = [run_row(run_id, started_at, hardware, network)]
    return {
        "raw": write_csv(ctx.results.benchmark_raw(run_id), RAW_COLUMNS, raw_rows(run_id, results)),
        "summary": write_csv(ctx.results.benchmark_summary(run_id), SUMMARY_COLUMNS, summary),
        "run": write_csv(ctx.results.benchmark_run(run_id), RUN_COLUMNS, run),
        "cumulative": append_csv(ctx.results.benchmark_cumulative(), SUMMARY_COLUMNS, summary),
        "runs": append_csv(ctx.results.benchmark_runs(), RUN_COLUMNS, run),
    }
