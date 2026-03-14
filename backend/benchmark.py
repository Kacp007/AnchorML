"""
Benchmark
Measures performance of the major subsystems: hashing, blockchain
transactions, AI inference, and the full end-to-end pipeline.
"""

import hashlib
import logging
import os
import statistics
import tempfile
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    name: str
    iterations: int
    times_ms: List[float]
    extra: Dict = field(default_factory=dict)

    @property
    def avg_ms(self) -> float:
        return statistics.mean(self.times_ms) if self.times_ms else 0.0

    @property
    def median_ms(self) -> float:
        return statistics.median(self.times_ms) if self.times_ms else 0.0

    @property
    def p95_ms(self) -> float:
        return self._percentile(95)

    @property
    def p99_ms(self) -> float:
        return self._percentile(99)

    @property
    def min_ms(self) -> float:
        return min(self.times_ms) if self.times_ms else 0.0

    @property
    def max_ms(self) -> float:
        return max(self.times_ms) if self.times_ms else 0.0

    @property
    def total_s(self) -> float:
        return sum(self.times_ms) / 1000.0

    def _percentile(self, p: int) -> float:
        if not self.times_ms:
            return 0.0
        sorted_t = sorted(self.times_ms)
        idx = int(len(sorted_t) * p / 100)
        idx = min(idx, len(sorted_t) - 1)
        return sorted_t[idx]

    def as_dict(self) -> Dict:
        return {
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
        """Measure SHA-256 throughput for various file sizes."""
        if file_sizes_kb is None:
            file_sizes_kb = [1, 10, 100, 1024, 10240]

        results = []
        for size_kb in file_sizes_kb:
            data = os.urandom(size_kb * 1024)
            times = []
            for _ in range(self.iterations):
                t0 = time.perf_counter()
                hashlib.sha256(data).hexdigest()
                times.append((time.perf_counter() - t0) * 1000)
            results.append(BenchmarkResult(
                name=f"hash_{size_kb}kb",
                iterations=self.iterations,
                times_ms=times,
                extra={"size_kb": size_kb},
            ))
        return results

    def bench_blockchain_store(self) -> BenchmarkResult:
        """Measure storeRecord transaction latency on InferenceStore."""
        if not self._bc:
            raise RuntimeError("Blockchain service required for this benchmark")

        times = []
        dummy_in = hashlib.sha256(b"bench_input").hexdigest()
        dummy_out = hashlib.sha256(b"bench_output").hexdigest()

        for i in range(self.iterations):
            t0 = time.perf_counter()
            self._bc.store_inference(f"bench-{i}", dummy_in, dummy_out)
            times.append((time.perf_counter() - t0) * 1000)

        return BenchmarkResult(
            name="blockchain_store",
            iterations=self.iterations,
            times_ms=times,
        )

    def bench_blockchain_read(self) -> BenchmarkResult:
        """Measure getRecord read latency (no gas cost)."""
        if not self._bc:
            raise RuntimeError("Blockchain service required for this benchmark")

        count = self._bc.get_inference_count()
        if count == 0:
            dummy_in = hashlib.sha256(b"bench").hexdigest()
            dummy_out = hashlib.sha256(b"bench").hexdigest()
            self._bc.store_inference("bench", dummy_in, dummy_out)
            count = 1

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
            raise RuntimeError(
                "Both inference and blockchain services required"
            )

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
        """Store N records in sequence, measuring total time per batch size."""
        if not self._bc:
            raise RuntimeError("Blockchain service required for this benchmark")

        if batch_sizes is None:
            batch_sizes = [1, 5, 10, 25, 50]

        dummy_in = hashlib.sha256(b"scale_in").hexdigest()
        dummy_out = hashlib.sha256(b"scale_out").hexdigest()

        results = []
        for n in batch_sizes:
            t0 = time.perf_counter()
            for i in range(n):
                self._bc.store_inference(f"scale-{n}-{i}", dummy_in, dummy_out)
            total = (time.perf_counter() - t0) * 1000
            results.append(BenchmarkResult(
                name=f"scalability_{n}",
                iterations=n,
                times_ms=[total],
                extra={"batch_size": n, "total_ms": round(total, 3)},
            ))
        return results

    # ------------------------------------------------------------------
    # Run all
    # ------------------------------------------------------------------

    def run_all(self) -> Dict[str, List[Dict]]:
        """Execute every available benchmark and return a summary dict."""
        summary: Dict[str, List[Dict]] = {}

        summary["hashing"] = [r.as_dict() for r in self.bench_hashing()]

        if self._bc:
            summary["blockchain_store"] = [self.bench_blockchain_store().as_dict()]
            summary["blockchain_read"] = [self.bench_blockchain_read().as_dict()]
            summary["scalability"] = [r.as_dict() for r in self.bench_scalability()]

        if self._inf:
            summary["inference"] = [self.bench_inference().as_dict()]

        if self._inf and self._bc:
            summary["end_to_end"] = [self.bench_e2e().as_dict()]

        return summary
