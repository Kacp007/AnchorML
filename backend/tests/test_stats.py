import statistics
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import BenchmarkResult
from core.stats import format_pm, percentile, summarize


class StatsTests(unittest.TestCase):
    def test_summarize_known_values(self):
        values = list(range(1, 101))  # 1..100
        s = summarize(values)
        self.assertEqual(s["n"], 100)
        self.assertAlmostEqual(s["mean"], 50.5)
        self.assertAlmostEqual(s["sd"], statistics.stdev(values))
        self.assertAlmostEqual(s["median"], 50.5)
        # Linear interpolation: (n-1)*0.95 = 94.05 -> 95 + 0.05
        self.assertAlmostEqual(s["p95"], 95.05)
        self.assertEqual((s["min"], s["max"]), (1, 100))

    def test_percentile_matches_the_documented_method(self):
        data = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
        self.assertAlmostEqual(percentile(data, 95), 7.5)  # numpy default
        self.assertAlmostEqual(percentile(data, 50), statistics.median(data))
        self.assertAlmostEqual(
            percentile(data, 95),
            statistics.quantiles(data, n=100, method="inclusive")[94])

    def test_summarize_skips_missing(self):
        s = summarize([None, "", 2.0, 4.0])
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["mean"], 3.0)

    def test_summarize_empty_and_single(self):
        self.assertEqual(summarize([])["n"], 0)
        self.assertIsNone(summarize([])["mean"])
        self.assertEqual(summarize([7])["sd"], 0.0)

    def test_format_pm(self):
        self.assertEqual(format_pm(12.345, 0.5, 1), "12.3 ± 0.5")
        self.assertEqual(format_pm(None, None, 1), "")

    def test_ui_benchmark_uses_the_same_percentile(self):
        result = BenchmarkResult(name="x", iterations=100, times_ms=list(range(1, 101)))
        self.assertAlmostEqual(result.p95_ms, 95.05)
        self.assertAlmostEqual(result.p95_ms, summarize(range(1, 101))["p95"])


if __name__ == "__main__":
    unittest.main()
