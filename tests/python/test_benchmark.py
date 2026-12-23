"""The synthetic benchmark (``anchor-ml benchmark``).

Its calls are pinned (model id, hashes, strings, order), because results
measured with it earlier stay comparable only while it sends the same
transactions.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from anchor_ml.core.config import Config
from anchor_ml.core.context import resolve_context
from anchor_ml.core.csvio import read_csv
from anchor_ml.core.hashing import sha256_text
from anchor_ml.core.stats import summarize
from anchor_ml.measurement import benchmark as synthetic
from anchor_ml.measurement.benchmark import Benchmark, BenchmarkResult

HARDWARE = {"python": "3.13.5", "cpu": "test cpu", "cpu_cores": 4, "ram_gb": 8.0, "gpu": ""}


class StubChain:
    address = "0x" + "ab" * 20
    w3 = None

    def __init__(self):
        self.calls = []
        self.records = 0

    def store_inference(self, model_id, input_hash, output_hash):
        self.calls.append(("store", model_id, input_hash, output_hash))
        self.records += 1
        return {"receipt": SimpleNamespace(gas_used=152212, tx_cost_wei=1000 + self.records)}

    def register_model(self, **fields):
        self.calls.append(("register", fields))
        return {"receipt": SimpleNamespace(gas_used=326071, tx_cost_wei=None)}

    def get_inference_count(self):
        return self.records

    def get_inference(self, record_id):
        self.calls.append(("read", record_id))


class StubInference:
    def __init__(self, blockchain_service):
        self.bc = blockchain_service
        self.calls = []

    def run(self, query, store_on_chain):
        self.calls.append((query, store_on_chain))
        if store_on_chain:
            self.bc.store_inference(7, sha256_text(query), sha256_text("answer"))


def _run(iterations=3):
    bc = StubChain()
    inf = StubInference(bc)
    with mock.patch.object(synthetic, "capture_hardware", return_value=dict(HARDWARE)):
        hardware, results = Benchmark(bc, inf, iterations=iterations).run_results()
    return bc, inf, hardware, results


class BenchmarkResultTests(unittest.TestCase):
    def test_uses_the_shared_percentile(self):
        result = BenchmarkResult(name="x", iterations=100, times_ms=list(range(1, 101)))
        self.assertAlmostEqual(result.p95_ms, 95.05)
        self.assertAlmostEqual(result.p95_ms, summarize(range(1, 101))["p95"])

    def test_sd_is_the_sample_sd(self):
        result = BenchmarkResult(name="x", iterations=3, times_ms=[1.0, 2.0, 3.0])
        self.assertAlmostEqual(result.as_dict()["sd_ms"], 1.0)

    def test_unknown_costs_are_left_out(self):
        result = BenchmarkResult(name="x", iterations=2, times_ms=[1.0, 1.0],
                                 gas_used=[10, 20], tx_cost_wei=[])
        self.assertEqual(result.as_dict()["avg_gas"], 15.0)
        self.assertEqual(result.as_dict()["avg_cost_gwei"], 0.0)


class BenchmarkRunTests(unittest.TestCase):
    def test_runs_every_benchmark_in_the_fixed_order(self):
        _, _, _, results = _run()
        self.assertEqual(
            [(group, r.name) for group, r in results],
            [("hashing", "hash_1kb"), ("hashing", "hash_10kb"), ("hashing", "hash_100kb"),
             ("hashing", "hash_1024kb"), ("hashing", "hash_10240kb"),
             ("blockchain_register", "blockchain_register"),
             ("blockchain_store", "blockchain_store"),
             ("blockchain_read", "blockchain_read"),
             ("inference", "inference_latency"),
             ("end_to_end", "end_to_end")],
        )
        self.assertTrue(all(len(r.times_ms) == 3 for _, r in results))

    def test_sends_the_same_transactions_as_before(self):
        bc, inf, _, _ = _run(iterations=2)
        registers = [c[1] for c in bc.calls if c[0] == "register"]
        self.assertEqual([r["model_name"] for r in registers], ["bench_0", "bench_1"])
        self.assertEqual(registers[0], {
            "model_name": "bench_0",
            "model_version": "1.0.0",
            "model_hash": sha256_text("bench_model"),
            "dataset_hash": sha256_text("bench_data"),
            "training_params": "{}",
            "accuracy": 9000,
            "model_type": "benchmark",
            "description": "benchmark",
            "provenance_hash": sha256_text("bench_manifest"),
            "metadata_uri": "bench://manifest",
        })
        stores = [c for c in bc.calls if c[0] == "store"][:2]
        self.assertEqual(stores, [("store", 1, sha256_text("bench_input"), sha256_text("bench_output"))] * 2)
        self.assertEqual([c for c in bc.calls if c[0] == "read"], [("read", 1), ("read", 1)])
        self.assertEqual(inf.calls, [("Is this a positive review?", False)] * 2
                         + [("Can I get a loan?", True)] * 2)

    def test_reading_an_empty_store_writes_one_record_first(self):
        bc = StubChain()
        Benchmark(bc, None, iterations=1).bench_blockchain_read()
        self.assertEqual(bc.calls[0], ("store", 1, sha256_text("bench"), sha256_text("bench")))

    def test_without_services_only_hashing_runs(self):
        with mock.patch.object(synthetic, "capture_hardware", return_value=dict(HARDWARE)):
            summary = Benchmark(iterations=1).run_all()
        self.assertEqual(list(summary), ["hardware", "hashing"])
        self.assertEqual(summary["hardware"], [HARDWARE])


class BenchmarkCsvTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.ctx = resolve_context("bench", environ={}, root=Path(self.directory.name))

    def write(self, run_id):
        _, _, hardware, results = _run(iterations=2)
        network = {"network": "bench", "client_version": "anvil/v1.7.1"}
        return synthetic.write_results(self.ctx, run_id, "2026-12-20T00:00:00+00:00",
                                       hardware, network, results)

    def test_files_carry_the_network_and_the_run(self):
        paths = self.write("20261220T000000Z")
        self.assertEqual(paths["raw"].name, "bench_benchmark_20261220T000000Z_raw.csv")
        self.assertEqual(paths["summary"].name, "bench_benchmark_20261220T000000Z_summary.csv")
        self.assertEqual(paths["cumulative"].name, "bench_benchmark.csv")
        self.assertEqual(paths["raw"].parent, self.ctx.results.directory)

    def test_raw_has_one_row_per_iteration_with_its_gas(self):
        rows = read_csv(self.write("r1")["raw"])
        self.assertEqual(len(rows), 10 * 2)
        stores = [r for r in rows if r["name"] == "blockchain_store"]
        self.assertEqual([r["iteration"] for r in stores], ["1", "2"])
        self.assertEqual({r["gas_used"] for r in stores}, {"152212"})
        self.assertNotEqual(stores[0]["tx_cost_wei"], "")
        registers = [r for r in rows if r["name"] == "blockchain_register"]
        self.assertEqual({r["tx_cost_wei"] for r in registers}, {""})
        hashes = [r for r in rows if r["group"] == "hashing"]
        self.assertEqual(hashes[0]["size_kb"], "1")
        self.assertEqual(hashes[0]["gas_used"], "")

    def test_summary_rows_and_the_run_file(self):
        paths = self.write("r1")
        rows = read_csv(paths["summary"])
        self.assertEqual(len(rows), 10)
        self.assertEqual(list(rows[0]), synthetic.SUMMARY_COLUMNS)
        store = next(r for r in rows if r["name"] == "blockchain_store")
        self.assertEqual(store["avg_gas"], "152212.0")
        self.assertEqual(store["run_id"], "r1")
        [run] = read_csv(paths["run"])
        self.assertEqual(list(run), synthetic.RUN_COLUMNS)
        self.assertEqual((run["run_id"], run["cpu"]), ("r1", "test cpu"))
        self.assertEqual(run["client_version"], "anvil/v1.7.1")

    def test_cumulative_file_collects_every_run(self):
        self.write("r1")
        path = self.write("r2")["cumulative"]
        self.assertEqual({r["run_id"] for r in read_csv(path)}, {"r1", "r2"})


class BenchmarkCommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Imported here: the CLI pulls in the training and inference stacks.
        from click.testing import CliRunner

        from anchor_ml.cli import app
        cls.app = app
        cls.runner = CliRunner()

    def test_runs_the_suite_and_writes_the_csvs(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = resolve_context("bench", environ={}, root=Path(directory))
            bc = StubChain()
            with Config.using(ctx), \
                    mock.patch.object(self.app, "activate_network", return_value=ctx), \
                    mock.patch.object(self.app, "blockchain", return_value=bc), \
                    mock.patch("anchor_ml.inference.service.InferenceService", StubInference), \
                    mock.patch("anchor_ml.measurement.environment.describe_network",
                               return_value={"network": "bench"}), \
                    mock.patch.object(synthetic, "capture_hardware", return_value=dict(HARDWARE)):
                result = self.runner.invoke(self.app.cli, ["benchmark", "-n", "2"])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("--- blockchain_store ---", result.stdout)
            self.assertIn("gas=    152212", result.stdout)
            written = sorted(p.name for p in ctx.results.directory.iterdir())
        self.assertEqual(len(written), 5)
        self.assertIn("bench_benchmark.csv", written)
        self.assertIn("bench_benchmark_runs.csv", written)

    def test_zero_iterations_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = resolve_context("bench", environ={}, root=Path(directory))
            with mock.patch.object(self.app, "activate_network", return_value=ctx):
                result = self.runner.invoke(self.app.cli, ["benchmark", "-n", "0"])
        self.assertEqual(result.exit_code, 2)


if __name__ == "__main__":
    unittest.main()
