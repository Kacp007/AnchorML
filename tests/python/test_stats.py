import statistics
import unittest

from anchor_ml.core.stats import format_pm, ols_slope, percentile, summarize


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

    def test_ols_slope_and_standard_error(self):
        xs, ys = [1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 10.1]
        slope, se, n = ols_slope(xs, ys)
        # Reference values from statistics.linear_regression and the textbook SE.
        self.assertAlmostEqual(slope, statistics.linear_regression(xs, ys).slope)
        self.assertAlmostEqual(slope, 1.99)
        self.assertAlmostEqual(se, 0.0597216, places=6)
        self.assertEqual(n, 5)

    def test_ols_slope_needs_three_points_and_varying_x(self):
        self.assertIsNone(ols_slope([1, 2], [1, 2]))
        self.assertIsNone(ols_slope([4, 4, 4], [1, 2, 3]))
        # Pairs with a missing value are skipped.
        slope, _, n = ols_slope([0, 1, None, 2, 3, 4], [0, 2, 9, 4, 6, ""])
        self.assertEqual((slope, n), (2.0, 4))


if __name__ == "__main__":
    unittest.main()
