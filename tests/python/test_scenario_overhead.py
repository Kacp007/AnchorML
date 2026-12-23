import time
import unittest
from pathlib import Path
from unittest import mock

from anchor_ml.chain import BlockchainService
from anchor_ml.core.csvio import read_csv
from anchor_ml.core.hashing import normalize_hash, sha256_directory, sha256_file, sha256_text
from anchor_ml.integrity.record_salts import find_salts
from fake_chain import FakeProject, FakeProvider, fake_web3, receipt
from anchor_ml.measurement.scenarios.overhead import QUERY, OverheadScenario
from anchor_ml.measurement.registry import ScenarioOptions, load
from anchor_ml.measurement.runner import Runner


class FakeInference:
    """Answers every query after a fixed delay."""

    def __init__(self, delay_s=0.002, answer="positive", load_s=0.003):
        self.delay_s = delay_s
        self.load_s = load_s
        self.answer = answer
        self.calls = []
        self.loaded = False
        self.cache_clears = 0

    def clear_model_cache(self):
        self.cache_clears += 1
        self.loaded = False

    def infer(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if not self.loaded:
            time.sleep(self.load_s)
            self.loaded = True
        time.sleep(self.delay_s)
        return self.answer


class OverheadTestCase(unittest.TestCase):
    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy("bench", 31337)
        self.ctx = self.project.context("bench")
        self.provider = FakeProvider(chain_id=31337)
        self.provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0])
        # No event logs in the fake receipts: ids come from the counters.
        self.provider.handlers["eth_call"] = lambda p: "0x" + f"{3:064x}"
        self.bc = BlockchainService(context=self.ctx, web3=fake_web3(self.provider),
                                    sleep=lambda s: None)
        self.artifact = self.project.root / "models" / "demo_v1.0.0.joblib"
        self.artifact.parent.mkdir()
        self.artifact.write_bytes(b"not really a model")
        self.inference = FakeInference()

    def scenario(self, artifact="models/demo_v1.0.0.joblib", **kw):
        return OverheadScenario(self.bc, artifact=Path(artifact), inference=self.inference, **kw)

    def run_scenario(self, scenario=None, repetitions=3, seed=5):
        scenario = scenario or self.scenario()
        runner = Runner(self.bc, scenario, repetitions=repetitions, seed=seed,
                        results=self.ctx.results, log=lambda line: None)
        return scenario, runner.run()


class OverheadScenarioTests(OverheadTestCase):
    def test_all_five_variants_run_in_every_repetition(self):
        _, result = self.run_scenario()
        self.assertIsNone(result.aborted)
        raw = read_csv(result.raw_path)
        measured = [r for r in raw if r["warmup"] == "False"]
        for repetition in ("0", "1", "2"):
            variants = [r["variant"] for r in measured if r["repetition"] == repetition]
            self.assertEqual(sorted(variants), ["V0", "V0c", "V1", "V2", "V3"])
        reps = read_csv(result.repetitions_path)
        for row in reps:
            mine = sorted((r for r in measured if r["repetition"] == row["repetition"]),
                          key=lambda r: int(r["order"]))
            self.assertEqual(row["variant_order"], ",".join(r["variant"] for r in mine))
        # Setup registration, 3 warm-up V3 pipelines (2 tx each), then per
        # repetition V2 (1 tx) and V3 (2 tx).
        self.assertEqual(self.provider.methods().count("eth_sendRawTransaction"), 1 + 6 + 3 * 3)
        warm = [r for r in raw if r["warmup"] == "True"]
        self.assertEqual([r["variant"] for r in warm], ["V3"] * 3)
        self.assertTrue(all(q == QUERY for q, _ in self.inference.calls))
        # Only the cold variant clears the model cache, once per repetition.
        self.assertEqual(self.inference.cache_clears, 3)

    def test_the_order_is_reproducible_from_the_seed(self):
        orders = []
        for run_id in ("a", "b"):
            _, result = self.run_scenario(self.scenario(run_id=run_id), repetitions=4, seed=9)
            orders.append([r["variant_order"] for r in read_csv(result.repetitions_path)])
        self.assertEqual(orders[0], orders[1])
        self.assertGreater(len(set(orders[0])), 1)

    def test_differences_are_paired_within_the_repetition(self):
        _, result = self.run_scenario()
        for row in read_csv(result.repetitions_path):
            v = [float(row[f"v{i}_ms"]) for i in range(4)]
            cold = float(row["v0_cold_ms"])
            self.assertAlmostEqual(float(row["d_load_ms"]), cold - v[0], places=9)
            # The fake loads for 3 ms whenever its cache was cleared.
            self.assertGreater(cold - v[0], 2.0)
            self.assertAlmostEqual(float(row["d_hash_ms"]), v[1] - v[0], places=9)
            self.assertAlmostEqual(float(row["d_store_ms"]), v[2] - v[1], places=9)
            self.assertAlmostEqual(float(row["d_audit_ms"]), v[3] - v[2], places=9)
            # Inference has a fixed 2 ms delay in every variant.
            self.assertGreaterEqual(v[0], 2.0)
            self.assertGreater(float(row["v2_send_ms"]), v[1] - 1.0)
            self.assertLess(float(row["v2_send_ms"]), v[2])
            self.assertEqual((row["store_gas"], row["audit_gas"]), ("40000", "40000"))

    def test_hashing_variants_salt_the_record_like_the_app(self):
        with mock.patch.object(self.bc, "store_inference_call",
                               wraps=self.bc.store_inference_call) as store:
            _, result = self.run_scenario(repetitions=2)
        salt_files = self.ctx.state.record_salts.glob("salt_*.json")
        # V1-V3 of 2 repetitions plus 3 warm-up pipelines each write one.
        self.assertEqual(len(salt_files), 3 * 2 + 3)
        self.assertEqual(salt_files[0].parent.name, "bench")
        stored = {normalize_hash(c.args[1]) for c in store.call_args_list}
        self.assertNotIn(sha256_text(QUERY), stored)
        for call in store.call_args_list:
            salts = find_salts(self.ctx.state.record_salts, call.args[1])
            self.assertEqual(salts.hashes(QUERY, "positive"),
                             (normalize_hash(call.args[1]), normalize_hash(call.args[2])))
        measured = [r for r in read_csv(result.raw_path)
                    if r["warmup"] == "False" and r["variant"] not in ("V0", "V0c")]
        self.assertTrue(all(float(r["salt_store_ms"]) > 0 for r in measured))

    def test_the_audit_payload_has_a_constant_size(self):
        with mock.patch.object(self.bc, "record_audit_call", wraps=self.bc.record_audit_call) as audit:
            self.run_scenario(repetitions=4)
        payloads = [call.kwargs for call in audit.call_args_list]
        self.assertEqual(len(payloads), 3 + 4)
        self.assertEqual(len({len(p["result"]) for p in payloads}), 1)
        first = payloads[0]
        self.assertEqual((first["audit_type"], first["score"], first["is_passed"]),
                         ("inference", 100, True))
        self.assertIn('"operation":"inference"', first["result"])

    def test_setup_registers_the_artifact_with_its_real_hash(self):
        with mock.patch.object(self.bc, "register_model", wraps=self.bc.register_model) as reg:
            scenario, result = self.run_scenario(repetitions=1)
        self.assertEqual(reg.call_args.kwargs["model_hash"], sha256_file(self.artifact))
        self.assertEqual(scenario.model_id, 3)
        row = read_csv(result.repetitions_path)[0]
        self.assertEqual(row["artifact_sha256"], sha256_file(self.artifact))
        self.assertEqual(row["subject"], "demo_v1.0.0.joblib")

    def test_a_model_folder_is_hashed_canonically(self):
        folder = self.project.root / "models" / "clf_v1.0.0"
        folder.mkdir()
        (folder / "config.json").write_text("{}", encoding="utf-8")
        (folder / "README.md").write_text("model card", encoding="utf-8")
        scenario = self.scenario("models/clf_v1.0.0", model_id=8)
        scenario.setup(None, lambda line: None)
        self.assertEqual(scenario.artifact_sha256, sha256_directory(folder, canonical_artifact=True))
        self.assertEqual(scenario.model_id, 8)

    def test_summary_and_file_names(self):
        scenario, result = self.run_scenario()
        rows = read_csv(result.summary_path)
        self.assertEqual(len(rows), len(scenario.metrics))
        self.assertEqual({r["subject"] for r in rows}, {"demo_v1.0.0.joblib"})
        n = {r["metric"]: (r["level"], r["n"]) for r in rows}
        self.assertEqual(n["d_store_ms"], ("repetition", "3"))
        # Steps per variant that runs them: hashing in V1-V3, storing in V2-V3.
        self.assertEqual((n["hash_ms"], n["salt_store_ms"], n["store_ms"], n["audit_ms"]),
                         (("unit", "9"), ("unit", "9"), ("unit", "6"), ("unit", "3")))
        self.assertEqual({(r["param"], r["k"]) for r in rows}, {("pipeline", "1")})
        self.assertTrue(result.raw_path.name.startswith("bench_overhead_"))
        self.assertEqual(result.cumulative_path.name, "bench_overhead.csv")

    def test_the_cost_estimate_covers_every_write(self):
        planned = {p.label: p.count for p in self.scenario().planned_calls(5)}
        self.assertEqual(planned, {"storeRecord": 2 * 5 + 3, "recordAudit": 5 + 3,
                                   "registerModel": 1})

    def test_a_missing_artifact_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            self.scenario("models/nope.joblib")


class OverheadRegistryTests(OverheadTestCase):
    def test_one_scenario_per_artifact_with_distinct_run_ids(self):
        other = self.project.root / "models" / "other_v1.0.0.joblib"
        other.write_bytes(b"x")
        built = load()["overhead"].build(self.bc, ScenarioOptions(
            run_id="r", artifacts=[Path("models/demo_v1.0.0.joblib"), other]))
        self.assertEqual([s.subject for s in built], ["demo_v1.0.0.joblib", "other_v1.0.0.joblib"])
        self.assertEqual([s.run_id for s in built], ["r-1", "r-2"])
        self.assertEqual([s.default_repetitions for s in built], [30, 30])

    def test_a_model_id_needs_a_single_artifact(self):
        with self.assertRaises(ValueError):
            load()["overhead"].build(self.bc, ScenarioOptions(
                model_id=4, artifacts=[Path("models/demo_v1.0.0.joblib")] * 2))

    def test_the_defaults_must_exist(self):
        with self.assertRaises(FileNotFoundError) as caught:
            load()["overhead"].build(self.bc, ScenarioOptions())
        self.assertIn("--network bench training-matrix --only S2,H1", str(caught.exception))

    def test_the_defaults_come_from_the_network_models_folder(self):
        models = self.ctx.state.models.primary
        (models / "matrix_distilbert_s400_v1.0.0").mkdir(parents=True)
        (models / "matrix_distilbert_s400_v1.0.0" / "config.json").write_text("{}", encoding="utf-8")
        (models / "matrix_logreg_s2000_v1.0.0.joblib").write_bytes(b"x")
        built = load()["overhead"].build(self.bc, ScenarioOptions(run_id="r"))
        self.assertEqual([s.artifact.parent for s in built], [models, models])
        self.assertEqual([s.subject for s in built],
                         ["matrix_logreg_s2000_v1.0.0.joblib", "matrix_distilbert_s400_v1.0.0"])


if __name__ == "__main__":
    unittest.main()
