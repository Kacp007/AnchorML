import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.blockchain import BlockchainService
from core.csvio import read_csv
from fake_chain import FakeProject, FakeProvider, fake_web3, receipt
from scenarios.registry import ScenarioOptions, load
from scenarios.runner import Runner
from scenarios.sequential import SequentialScenario


class SequentialScenarioTests(unittest.TestCase):
    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy("bench", 31337)
        self.ctx = self.project.context("bench")
        self.provider = FakeProvider(chain_id=31337)
        gas = iter(range(150_000, 151_000))
        self.provider.handlers["eth_getTransactionReceipt"] = (
            lambda p: receipt(p[0], gas_used=next(gas)))
        # No event logs in the fake receipts: ids come from the counters.
        self.provider.handlers["eth_call"] = lambda p: "0x" + f"{3:064x}"
        self.bc = BlockchainService(context=self.ctx, web3=fake_web3(self.provider),
                                    sleep=lambda s: None)

    def run_scenario(self, **kw):
        scenario = SequentialScenario(self.bc, ks=[3, 1], **kw)
        runner = Runner(self.bc, scenario, repetitions=2, seed=3,
                        results=self.ctx.results, log=lambda line: None)
        return scenario, runner.run()

    def test_k_transactions_per_series_plus_warmup_and_setup(self):
        scenario, result = self.run_scenario()
        self.assertIsNone(result.aborted)
        self.assertEqual(scenario.model_id, 3)
        # (1 + 3) x 2 measured, 1 warm-up, 1 setup registerModel.
        self.assertEqual(self.provider.methods().count("eth_sendRawTransaction"), 8 + 1 + 1)
        raw = read_csv(result.raw_path)
        self.assertEqual(len([r for r in raw if r["warmup"] == "False"]), 8)
        self.assertEqual(len([r for r in raw if r["warmup"] == "True"]), 1)
        series = [r for r in raw if r["k"] == "3" and r["repetition"] == "1"]
        self.assertEqual([r["index"] for r in series], ["0", "1", "2"])

    def test_per_record_metrics_follow_from_the_series(self):
        _, result = self.run_scenario()
        rows = read_csv(result.repetitions_path)
        self.assertEqual(len(rows), 4)
        for row in rows:
            k = int(row["k"])
            self.assertAlmostEqual(float(row["time_per_record_ms"]) * k, float(row["series_ms"]))
        units = [u.payload for u in result.units if not u.warmup]
        for record in result.records:
            mine = [u.payload["gas_used"] for u in result.units
                    if u.cell == record.cell and u.repetition == record.repetition]
            self.assertEqual(record.result.metrics["gas_per_record"], sum(mine) / len(mine))
        self.assertEqual(len(units), 8)

    def test_summary_rows_for_every_cell_at_both_levels(self):
        _, result = self.run_scenario()
        rows = read_csv(result.summary_path)
        for k in ("1", "3"):
            levels = {(r["metric"], r["level"]) for r in rows if r["k"] == k}
            self.assertEqual(levels, {
                ("series_ms", "repetition"), ("time_per_record_ms", "repetition"),
                ("gas_per_record", "repetition"), ("total_ms", "unit"), ("gas_used", "unit")})
        totals = {r["k"]: r["n"] for r in rows if r["metric"] == "total_ms"}
        self.assertEqual(totals, {"1": "2", "3": "6"})
        self.assertTrue(result.raw_path.name.startswith("bench_sequential_"))
        self.assertEqual(result.cumulative_path.name, "bench_sequential.csv")

    def test_an_existing_model_skips_the_setup_registration(self):
        _, result = self.run_scenario(model_id=9)
        self.assertEqual(self.provider.methods().count("eth_sendRawTransaction"), 8 + 1)

    def test_the_cost_estimate_covers_every_record(self):
        scenario = SequentialScenario(self.bc, ks=[1, 10])
        planned = {p.label: p.count for p in scenario.planned_calls(3)}
        self.assertEqual(planned, {"storeRecord": 11 * 3 + 1, "registerModel": 1})

    def test_registered_with_the_default_sizes(self):
        entry = load()["sequential"]
        scenario = entry.build(self.bc, ScenarioOptions())
        self.assertEqual([c.k for c in scenario.cells()], [1, 10, 100, 1000])
        self.assertEqual(scenario.default_repetitions, 10)

    def test_invalid_sizes_are_refused(self):
        with self.assertRaises(ValueError):
            SequentialScenario(self.bc, ks=[0, 10])


if __name__ == "__main__":
    unittest.main()
