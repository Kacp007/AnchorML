import json
import random
import unittest

from eth_abi import decode as abi_decode

from anchor_ml.chain import BlockchainService
from anchor_ml.core.csvio import read_csv
from fake_chain import FakeBatchStore, FakeProject, FakeProvider, fake_web3
from anchor_ml.measurement.scenarios.batched import PUBLIC_CHAIN_CHECKS, BatchedScenario, chain_sample
from anchor_ml.measurement.finality import FinalityTracker
from anchor_ml.measurement.registry import ScenarioOptions, load
from anchor_ml.measurement.runner import Runner


class BatchedTestCase(unittest.TestCase):
    network = "bench"
    chain_id = 31337

    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy(self.network, self.chain_id)
        self.ctx = self.project.context(self.network)
        self.provider = FakeProvider(chain_id=self.chain_id)
        self.store = FakeBatchStore(self.provider)
        self.bc = BlockchainService(context=self.ctx, web3=fake_web3(self.provider),
                                    sleep=lambda s: None)

    def runner(self, ks=(1, 4), repetitions=2, seed=3, **kw):
        scenario_kw = {k: kw.pop(k) for k in ("model_id",) if k in kw}
        scenario = BatchedScenario(self.bc, ks=list(ks), **scenario_kw)
        return scenario, Runner(self.bc, scenario, repetitions=repetitions, seed=seed,
                                results=self.ctx.results, log=lambda line: None, **kw)

    def run_scenario(self, **kw):
        scenario, runner = self.runner(**kw)
        return scenario, runner.run()

    def verify_calls(self):
        """(batch id, index, proof length) of every eth_call to verifyBatchRecord."""
        calls = []
        for method, params in self.provider.calls:
            if method != "eth_call":
                continue
            data = params[0].get("data") or params[0].get("input") or ""
            if data.startswith(FakeBatchStore.VERIFY):
                batch_id, index, _, _, proof = abi_decode(
                    ["uint256", "uint256", "bytes32", "bytes32", "bytes32[]"],
                    bytes.fromhex(data[10:]))
                calls.append((batch_id, index, len(proof)))
        return calls


class BatchedScenarioTests(BatchedTestCase):
    def test_one_root_per_cell_and_repetition_plus_warmup_and_setup(self):
        scenario, result = self.run_scenario()
        self.assertIsNone(result.aborted)
        self.assertEqual(scenario.model_id, 3)
        # 2 cells x 2 repetitions, 1 warm-up root, 1 setup registerModel.
        self.assertEqual(len(self.provider.sent), 4 + 1 + 1)
        self.assertEqual(len(self.store.batches), 5)
        self.assertEqual({model for model, _, _ in self.store.batches.values()}, {3})
        raw = read_csv(result.raw_path)
        self.assertEqual([r["warmup"] for r in raw].count("True"), 1)
        self.assertEqual([r["warmup"] for r in raw].count("False"), 4)
        self.assertEqual({r["op"] for r in raw}, {"storeBatchRoot"})

    def test_a_batch_file_per_anchored_batch(self):
        _, result = self.run_scenario()
        directory = self.ctx.state.batches.primary
        self.assertEqual(sorted(p.name for p in directory.iterdir()),
                         [f"batch_{i}.json" for i in range(1, 6)])
        reps = read_csv(result.repetitions_path)
        for row in reps:
            doc = json.loads((directory / f"batch_{row['batch_id']}.json").read_text("utf-8"))
            self.assertEqual((doc["status"], doc["count"]), ("anchored", int(row["k"])))
            self.assertEqual(doc["tx_hash"], row["tx_hash"])

    def test_gas_per_record_and_proof_sizes(self):
        _, result = self.run_scenario()
        reps = read_csv(result.repetitions_path)
        self.assertEqual(len(reps), 4)
        for row in reps:
            k = int(row["k"])
            self.assertEqual(float(row["gas_per_record"]) * k, float(row["root_gas"]))
            self.assertEqual(int(row["root_gas"]), FakeBatchStore.ROOT_GAS)
            expected = {1: 0, 4: 64}[k]
            self.assertEqual(float(row["proof_bytes_mean"]), expected)
            self.assertEqual(int(row["proof_bytes_max"]), expected)
            self.assertEqual(int(row["verify_gas"]), FakeBatchStore.VERIFY_GAS)
            # Instant finality on bench: safe and finality would repeat inclusion.
            self.assertNotIn("finality_ms", row)
            self.assertNotIn("safe_ms", row)

    def test_every_record_is_verified_on_chain_locally(self):
        _, result = self.run_scenario()
        calls = self.verify_calls()
        self.assertEqual(len(calls), (1 + 4) * 2)
        reps = read_csv(result.repetitions_path)
        for row in reps:
            mine = sorted(index for batch, index, _ in calls if batch == int(row["batch_id"]))
            self.assertEqual(mine, list(range(int(row["k"]))))
            self.assertEqual(int(row["chain_checks"]), int(row["k"]))

    def test_summary_rows_for_every_cell_and_metric(self):
        scenario, result = self.run_scenario()
        rows = read_csv(result.summary_path)
        # Every metric but safe_ms and finality_ms (instant finality), plus drift.
        self.assertEqual(len(rows), 2 * (len(scenario.metrics) - 2 + 1))
        self.assertEqual({r["level"] for r in rows if r["level"] != "drift"}, {"repetition"})
        self.assertEqual({r["k"] for r in rows if r["level"] == "drift"}, {"1", "4"})
        self.assertEqual({r["n"] for r in rows if r["level"] != "drift"}, {"2"})
        self.assertEqual(result.cumulative_path.name, "bench_batched.csv")

    def test_an_existing_model_skips_the_setup_registration(self):
        _, result = self.run_scenario(model_id=9)
        self.assertEqual(len(self.provider.sent), 4 + 1)
        self.assertEqual({model for model, _, _ in self.store.batches.values()}, {9})

    def test_a_rejected_proof_aborts_without_the_cumulative_file(self):
        self.store.verdict = False
        _, result = self.run_scenario()
        self.assertIn("VerificationFailed", result.aborted)
        self.assertIsNone(result.cumulative_path)
        self.assertFalse(self.ctx.results.scenario_cumulative("batched").exists())
        self.assertTrue(result.summary_path.exists())
        self.assertEqual(len(read_csv(result.repetitions_path)), 0)
        # The root of the failed repetition stays in the raw rows.
        raw = [r for r in read_csv(result.raw_path) if r["warmup"] == "False"]
        self.assertEqual(len(raw), 1)

    def test_the_cost_estimate_covers_every_root(self):
        scenario = BatchedScenario(self.bc, ks=[1, 10])
        planned = {p.label: p.count for p in scenario.planned_calls(3)}
        self.assertEqual(planned, {"storeBatchRoot": 2 * 3 + 1, "registerModel": 1})

    def test_registered_with_the_default_sizes(self):
        scenario = load()["batched"].build(self.bc, ScenarioOptions())
        self.assertEqual([c.k for c in scenario.cells()], [1, 10, 100, 1000])
        self.assertEqual(scenario.default_repetitions, 30)

    def test_invalid_sizes_are_refused(self):
        with self.assertRaises(ValueError):
            BatchedScenario(self.bc, ks=[0, 10])


class PublicNetworkTests(BatchedTestCase):
    network = "baseSepolia"
    chain_id = 84532

    def test_at_most_ten_chain_checks_per_batch_with_a_deepest_leaf(self):
        _, result = self.run_scenario(ks=(50,), repetitions=2, model_id=9,
                                      track_finality=False)
        self.assertIsNone(result.aborted)
        calls = self.verify_calls()
        reps = read_csv(result.repetitions_path)
        self.assertEqual(len(reps), 2)
        for row in reps:
            mine = [(index, depth) for batch, index, depth in calls
                    if batch == int(row["batch_id"])]
            self.assertEqual(len(mine), PUBLIC_CHAIN_CHECKS)
            self.assertEqual(len({index for index, _ in mine}), PUBLIC_CHAIN_CHECKS)
            # 50 leaves: proofs of 5 or 6 hashes; the deepest one is checked.
            self.assertEqual(max(depth for _, depth in mine), 6)
            self.assertIn(int(row["deepest_index"]), [index for index, _ in mine])
            self.assertEqual(int(row["proof_bytes_max"]), 6 * 32)

    def test_finality_is_read_after_the_wait(self):
        def blocks(params):
            ident = params[0]
            if ident in ("safe", "finalized"):
                return self.provider.block(500)
            number = (self.provider.block_number if ident in ("latest", "pending")
                      else int(ident, 16))
            return self.provider.block(number)

        self.provider.handlers["eth_getBlockByNumber"] = blocks
        scenario, runner = self.runner(ks=(2,), repetitions=1, model_id=9,
                                       finality_timeout_s=10)
        # A fast tracker instead of Base Sepolia's polling interval.
        runner.tracker = FinalityTracker(self.bc.w3, 0.01)
        runner.probe.tracker = runner.tracker
        result = runner.run()
        self.assertIsNone(result.incomplete)
        row = read_csv(result.repetitions_path)[0]
        self.assertNotEqual(row["safe_ms"], "")
        self.assertNotEqual(row["finality_ms"], "")
        self.assertGreaterEqual(float(row["finality_ms"]), float(row["inclusion_ms"]))
        summary = {r["metric"]: r for r in read_csv(result.summary_path)}
        self.assertEqual(summary["finality_ms"]["n"], "1")
        self.assertEqual(summary["safe_ms"]["note"], "tag")


class ChainSampleTests(unittest.TestCase):
    def test_all_records_without_a_limit(self):
        indexes, deepest = chain_sample([2, 3, 3, 2], random.Random(1), None)
        self.assertEqual(indexes, [0, 1, 2, 3])
        self.assertIn(deepest, (1, 2))

    def test_a_limited_sample_always_holds_a_deepest_leaf(self):
        lengths = [5] * 40 + [6] * 3 + [5] * 7
        for seed in range(50):
            indexes, deepest = chain_sample(lengths, random.Random(seed), 10)
            self.assertEqual(len(indexes), 10)
            self.assertEqual(len(set(indexes)), 10)
            self.assertIn(deepest, indexes)
            self.assertEqual(lengths[deepest], 6)

    def test_the_same_rng_draws_the_same_sample(self):
        lengths = [5] * 30 + [6] * 20
        self.assertEqual(chain_sample(lengths, random.Random(4), 10),
                         chain_sample(lengths, random.Random(4), 10))

    def test_a_single_record(self):
        self.assertEqual(chain_sample([0], random.Random(0), 10), ([0], 0))


if __name__ == "__main__":
    unittest.main()
