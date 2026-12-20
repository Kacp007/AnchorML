import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.context import resolve_context
from core.csvio import read_csv
from training import matrix_report


def _record(status="ok", **kw):
    base = {"id": "S1", "group": "sklearn", "backend": "sklearn/LogisticRegression",
            "max_samples": 500, "model_name": "m", "model_version": "1.0.0",
            "params": {"C": 1.0}, "status": status, "model_id": 3, "gas_used": 210000}
    base.update(kw)
    return base


class TrainingMatrixReportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def ctx(self, network):
        return resolve_context(network, environ={}, root=self.root)

    def test_each_network_gets_its_own_run_and_cumulative_csv(self):
        paths = {}
        for network in ("localhost", "baseSepolia"):
            ctx = self.ctx(network)
            rows = [matrix_report.csv_row("r1", ctx, _record(), "t")]
            run = matrix_report.write_run(ctx.results, "r1", rows)
            cumulative = matrix_report.append_completed(ctx.results, rows)
            paths[network] = (run, cumulative)
            self.assertEqual(run.name, f"{network}_training_matrix_r1.csv")
            self.assertEqual(cumulative.name, f"{network}_training_matrix.csv")
            self.assertEqual(read_csv(run)[0]["network"], network)
        self.assertFalse(set(paths["localhost"]) & set(paths["baseSepolia"]))

    def test_only_trained_rows_reach_the_cumulative_csv(self):
        ctx = self.ctx("baseSepolia")
        rows = [matrix_report.csv_row("r1", ctx, _record(status), "t")
                for status in ("ok", "failed", "skipped")]
        matrix_report.write_run(ctx.results, "r1", rows)
        matrix_report.append_completed(ctx.results, rows)
        self.assertEqual(len(read_csv(ctx.results.training_matrix_run("r1"))), 3)
        cumulative = read_csv(ctx.results.training_matrix_cumulative())
        self.assertEqual([r["status"] for r in cumulative], ["ok"])
        self.assertEqual(cumulative[0]["params"], '{"C":1.0}')  # canonical_json

    def test_nothing_trained_leaves_the_cumulative_csv_alone(self):
        ctx = self.ctx("baseSepolia")
        rows = [matrix_report.csv_row("r1", ctx, _record("failed"), "t")]
        self.assertIsNone(matrix_report.append_completed(ctx.results, rows))
        self.assertFalse(ctx.results.training_matrix_cumulative().exists())


if __name__ == "__main__":
    unittest.main()
