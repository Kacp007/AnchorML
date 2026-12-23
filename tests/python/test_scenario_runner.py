import unittest

from anchor_ml.chain import BlockchainService
from anchor_ml.core.csvio import read_csv
from fake_chain import FakeProject, FakeProvider, fake_web3, receipt
from anchor_ml.measurement.runner import (
    REPETITION,
    SUMMARY_COLUMNS,
    Cell,
    Metric,
    RepetitionResult,
    Runner,
    Scenario,
)

CELLS = [Cell("op", 1), Cell("op", 10), Cell("op", 100), Cell("other", 1)]


class ScriptedScenario(Scenario):
    """No chain work: every repetition reports k as its metric and k unit rows."""

    key = "scripted"
    subject = "demo"
    default_repetitions = 3
    warmup_runs = 1
    metrics = (
        Metric("series_ms", "ms", level=REPETITION, digits=1),
        Metric("value", "x", digits=2, note=lambda units: f"{len(units)} units"),
    )

    def __init__(self, *, fail_at=None, draws=0, send=False, run_id="r1"):
        super().__init__(run_id)
        self.fail_at = fail_at
        self.draws = draws
        self.send = send
        self.visits = []

    def cells(self):
        return list(CELLS)

    def warmup(self, probe, log):
        return [(cell, {"value": -1}) for cell in self.cells()]

    def run_repetition(self, probe, cell, repetition, rng):
        self.visits.append((repetition, cell))
        for _ in range(self.draws):
            rng.random()
        if self.send:
            probe.measure(probe.bc.store_inference_call(1, "11" * 32, "22" * 32),
                          op="store", iteration=repetition)
        if (repetition, cell) == self.fail_at:
            raise ConnectionError("cannot reach http://127.0.0.1:8545/key/SECRET99")
        return RepetitionResult(metrics={"series_ms": float(cell.k)},
                                units=[{"value": float(cell.k)} for _ in range(min(cell.k, 3))])


class RunnerTestCase(unittest.TestCase):
    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy("localhost", 1337)
        self.ctx = self.project.context("localhost", RPC_URL="http://127.0.0.1:8545/key/SECRET99")
        self.provider = FakeProvider(chain_id=1337)
        self.provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0])
        self.bc = BlockchainService(context=self.ctx, web3=fake_web3(self.provider),
                                    sleep=lambda s: None)

    def run_scenario(self, scenario, **kw):
        kw.setdefault("seed", 7)
        runner = Runner(self.bc, scenario, results=self.ctx.results, log=lambda line: None, **kw)
        return runner, runner.run()


class OrderTests(RunnerTestCase):
    def test_every_repetition_visits_a_permutation_of_the_cells(self):
        _, result = self.run_scenario(ScriptedScenario(), repetitions=5)
        self.assertEqual(len(result.visit_order), 5)
        for order in result.visit_order:
            self.assertCountEqual(order, CELLS)
        # Not the declared order every time (seed 7 shuffles).
        self.assertTrue(any(order != CELLS for order in result.visit_order))

    def test_the_same_seed_gives_the_same_order_and_plan_predicts_it(self):
        runner, first = self.run_scenario(ScriptedScenario(run_id="a"), repetitions=4)
        _, second = self.run_scenario(ScriptedScenario(run_id="b"), repetitions=4)
        self.assertEqual(first.visit_order, second.visit_order)
        self.assertEqual(runner.plan(), first.visit_order)
        _, other = self.run_scenario(ScriptedScenario(run_id="c"), repetitions=4, seed=8)
        self.assertNotEqual(first.visit_order, other.visit_order)

    def test_what_a_scenario_draws_does_not_shift_the_order(self):
        _, quiet = self.run_scenario(ScriptedScenario(run_id="a"), repetitions=4)
        _, busy = self.run_scenario(ScriptedScenario(run_id="b", draws=5), repetitions=4)
        self.assertEqual(quiet.visit_order, busy.visit_order)

    def test_the_seed_is_in_the_run_file(self):
        _, result = self.run_scenario(ScriptedScenario(), repetitions=2, seed=12345)
        [run] = read_csv(result.run_path)
        self.assertEqual(run["seed"], "12345")
        self.assertEqual(run["repetitions"], "2")
        self.assertEqual({r["run_id"] for r in read_csv(result.summary_path)}, {run["run_id"]})

    def test_a_missing_seed_is_drawn_and_recorded(self):
        runner = Runner(self.bc, ScriptedScenario(), results=None, log=lambda line: None)
        result = runner.run()
        self.assertEqual(result.seed, runner.seed)


class SummaryTests(RunnerTestCase):
    def test_one_row_per_cell_and_metric_with_level_and_n(self):
        _, result = self.run_scenario(ScriptedScenario(), repetitions=3)
        rows = read_csv(result.summary_path)
        self.assertEqual(list(rows[0]), SUMMARY_COLUMNS)
        self.assertEqual(len(rows), len(CELLS) * 2)
        by_key = {(r["param"], r["k"], r["metric"]): r for r in rows}
        series = by_key[("op", "10", "series_ms")]
        self.assertEqual((series["level"], series["n"], series["mean"]), ("repetition", "3", "10.0"))
        units = by_key[("op", "100", "value")]
        # 3 repetitions x 3 unit rows; the warm-up rows are not counted.
        self.assertEqual((units["level"], units["n"], units["min"]), ("unit", "9", "100.0"))
        self.assertEqual(units["note"], "9 units")
        self.assertEqual(units["subject"], "demo")
        self.assertEqual(read_csv(result.run_path)[0]["warmup"], "1")

    def test_repetition_and_raw_files(self):
        _, result = self.run_scenario(ScriptedScenario(), repetitions=2)
        self.assertEqual(result.repetitions_path.name, "localhost_scripted_r1_repetitions.csv")
        reps = read_csv(result.repetitions_path)
        self.assertEqual(len(reps), 2 * len(CELLS))
        self.assertEqual({r["position"] for r in reps}, {"0", "1", "2", "3"})
        raw = read_csv(result.raw_path)
        warm = [r for r in raw if r["warmup"] == "True"]
        self.assertEqual(len(warm), len(CELLS))
        self.assertEqual(result.cumulative_path.name, "localhost_scripted.csv")
        self.assertEqual(result.run_path.name, "localhost_scripted_r1_run.csv")
        self.assertEqual(result.runs_path.name, "localhost_scripted_runs.csv")

    def test_cells_without_measurements_still_get_rows(self):
        _, result = self.run_scenario(ScriptedScenario(fail_at=(0, CELLS[0])), seed=0)
        self.assertEqual(len(result.summary), len(CELLS) * 2)
        self.assertTrue(any(r["n"] == 0 for r in result.summary))


class AbortTests(RunnerTestCase):
    def test_an_exception_writes_partial_files_and_never_the_cumulative_one(self):
        runner, result = self.run_scenario(ScriptedScenario(fail_at=(1, CELLS[2])), repetitions=3)
        self.assertIn("ConnectionError", result.aborted)
        self.assertNotIn("SECRET99", result.aborted)
        self.assertTrue(result.raw_path.exists())
        self.assertTrue(result.repetitions_path.exists())
        self.assertTrue(result.summary_path.exists())
        self.assertEqual(read_csv(result.run_path)[0]["incomplete"], result.aborted)
        self.assertIsNone(result.cumulative_path)
        self.assertIsNone(result.runs_path)
        self.assertFalse(self.ctx.results.scenario_cumulative("scripted").exists())
        self.assertFalse(self.ctx.results.scenario_runs("scripted").exists())
        # The run stopped at the failing visit.
        self.assertEqual(len(result.visit_order), 2)

    def test_transactions_of_the_failed_repetition_are_kept_in_the_raw_rows(self):
        scenario = ScriptedScenario(fail_at=(0, CELLS[1]), send=True)
        _, result = self.run_scenario(scenario, repetitions=2)
        sent = [u for u in result.units if not isinstance(u.payload, dict)]
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].cell, CELLS[1])
        self.assertEqual(sent[0].repetition, 0)


class LateValuesScenario(ScriptedScenario):
    """Repetition metrics known only at the end of the run, plus info columns."""

    repetition_columns = ("tag",)

    def __init__(self, visits):
        super().__init__()
        self.visits_left = visits
        self.final = {}
        self.pending = []

    def run_repetition(self, probe, cell, repetition, rng):
        key = (repetition, cell)
        self.pending.append(key)
        self.visits_left -= 1
        if not self.visits_left:
            # Known only once every visit is over (as finality is).
            self.final = {(r, c): float(c.k * 10) for r, c in self.pending}
        return RepetitionResult(metrics={"series_ms": lambda: self.final.get(key)},
                                info={"tag": f"{cell.param}-{repetition}"})


class LateValueTests(RunnerTestCase):
    def test_callable_metrics_are_read_when_the_run_ends(self):
        _, result = self.run_scenario(LateValuesScenario(2 * len(CELLS)), repetitions=2)
        reps = read_csv(result.repetitions_path)
        self.assertEqual(list(reps[0])[:8], ["run_id", "scenario", "subject", "param", "k",
                                             "repetition", "position", "tag"])
        for row in reps:
            self.assertEqual(float(row["series_ms"]), int(row["k"]) * 10)
            self.assertEqual(row["tag"], f"{row['param']}-{row['repetition']}")
        series = {(r["param"], r["k"]): r for r in read_csv(result.summary_path)
                  if r["metric"] == "series_ms"}
        self.assertEqual(series[("op", "100")]["mean"], "1000.0")


if __name__ == "__main__":
    unittest.main()
