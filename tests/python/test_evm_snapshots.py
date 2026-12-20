"""EVM snapshots per cell visit, the stored_records column and the drift rows."""

import json
import tempfile
import unittest
from pathlib import Path

from anchor_ml.chain import BlockchainService
from anchor_ml.core.csvio import read_csv
from anchor_ml.core.networks import PROFILES, load_profiles
from anchor_ml.measurement.probe import TxProbe
from anchor_ml.measurement.runner import DRIFT, DRIFT_METRIC, RepetitionResult, Runner, drift_row
from anchor_ml.measurement.transactions import TX_COLUMNS, TxMeasurement
from fake_chain import FakeProject, FakeProvider, fake_web3, receipt, selector
from test_scenario_runner import CELLS, ScriptedScenario

COUNTS = {"modelCount()": 2, "recordCount()": 10, "batchCount()": 3, "auditCount()": 1}


def count_handler(counts):
    by_selector = {selector(name): value for name, value in counts.items()}

    def answer(params):
        return "0x" + f"{by_selector[params[0]['data'][:10]]:064x}"

    return answer


def tx(stored, inclusion, **kw):
    return TxMeasurement(run_id="r", network="bench", op="store", iteration=0, warmup=False,
                         tx_hash="0x01", nonce=0, tx_type=2, status="success",
                         stored_records=stored, inclusion_ms=inclusion, **kw)


class TxScenario(ScriptedScenario):
    """One storeRecord per visit, reported as the visit's unit."""

    metrics = ()

    def run_repetition(self, probe, cell, repetition, rng):
        m = probe.measure(probe.bc.store_inference_call(1, "11" * 32, "22" * 32),
                          op="store", iteration=repetition)
        return RepetitionResult(units=[m])


class BenchTestCase(unittest.TestCase):
    network, chain_id = "bench", 31337

    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy(self.network, self.chain_id)
        self.ctx = self.project.context(self.network)
        self.provider = FakeProvider(chain_id=self.chain_id)
        self.provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0])
        self.provider.handlers["eth_call"] = count_handler(COUNTS)
        self.bc = BlockchainService(context=self.ctx, web3=fake_web3(self.provider),
                                    sleep=lambda s: None)

    def run_scenario(self, scenario=None, **kw):
        kw.setdefault("seed", 7)
        runner = Runner(self.bc, scenario or TxScenario(),
                        results=self.ctx.results, log=lambda line: None, **kw)
        return runner, runner.run()

    def chain_steps(self):
        wanted = {"evm_snapshot", "evm_revert", "eth_sendRawTransaction"}
        return [(method, params) for method, params in self.provider.calls if method in wanted]


class ProfileTests(unittest.TestCase):
    def test_only_the_measurement_node_reverts(self):
        self.assertTrue(PROFILES["bench"].evm_snapshots)
        self.assertFalse(PROFILES["localhost"].evm_snapshots)
        self.assertFalse(PROFILES["baseSepolia"].evm_snapshots)

    def test_a_public_network_with_snapshots_is_refused(self):
        raw = {k: v for k, v in PROFILES["baseSepolia"].as_dict().items() if k != "key"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "networks.json"
            path.write_text(json.dumps({"networks": {"pub": {**raw, "evm_snapshots": True}}}),
                            encoding="utf-8")
            with self.assertRaises(ValueError):
                load_profiles(path)


class SnapshotRunTests(BenchTestCase):
    def test_every_visit_starts_from_a_reverted_snapshot(self):
        _, result = self.run_scenario(repetitions=2)
        self.assertIsNone(result.aborted)
        steps = self.chain_steps()
        # One snapshot after the warm-up, then revert + new snapshot + the
        # visit's transaction, for every one of the 8 visits.
        self.assertEqual([m for m, _ in steps],
                         ["evm_snapshot"] + ["evm_revert", "evm_snapshot",
                                             "eth_sendRawTransaction"] * 2 * len(CELLS))
        snapshot_ids = [hex(i) for i in range(2 * len(CELLS) + 1)]
        self.assertEqual([p[0] for m, p in steps if m == "evm_revert"], snapshot_ids[:-1])
        rows = read_csv(result.summary_path)
        self.assertEqual({r["evm_snapshots"] for r in rows}, {"per_visit"})

    def test_no_snapshot_leaves_the_chain_alone(self):
        _, result = self.run_scenario(repetitions=1, evm_snapshots=False)
        self.assertEqual({m for m, _ in self.chain_steps()}, {"eth_sendRawTransaction"})
        self.assertEqual({r["evm_snapshots"] for r in result.summary}, {"off"})

    def test_a_refused_revert_aborts_the_run(self):
        self.provider.handlers["evm_revert"] = lambda p: False
        _, result = self.run_scenario(repetitions=1)
        self.assertIn("evm_revert", result.aborted)
        self.assertIsNone(result.cumulative_path)

    def test_block_timestamps_are_read_before_the_blocks_are_reverted(self):
        runner, result = self.run_scenario(repetitions=1)
        calls = [m for m, _ in self.provider.calls
                 if m in ("evm_revert", "eth_getBlockByNumber", "eth_sendRawTransaction")]
        first_send = calls.index("eth_sendRawTransaction")
        next_revert = calls.index("evm_revert", first_send)
        self.assertIn("eth_getBlockByNumber", calls[first_send:next_revert])
        self.assertEqual(len(runner.probe.sent), len(CELLS))
        self.assertTrue(all(m.block_timestamp is not None for m in runner.probe.sent))
        # A revert rewinds the block clock, so block time is not compared
        # with the submit time.
        self.assertTrue(all(m.inclusion_block_s is None for m in runner.probe.sent))

    def test_without_snapshots_block_time_latency_is_kept(self):
        runner, _ = self.run_scenario(repetitions=1, evm_snapshots=False)
        self.assertTrue(all(m.inclusion_block_s is not None for m in runner.probe.sent))

    def test_every_transaction_row_carries_the_stored_records(self):
        _, result = self.run_scenario(repetitions=2)
        self.assertIn("stored_records", TX_COLUMNS)
        measured = [u.payload for u in result.units if isinstance(u.payload, TxMeasurement)]
        self.assertEqual(len(measured), 2 * len(CELLS))
        # The fake chain's counts never move: after each revert the visit
        # starts at the same 16 items.
        self.assertEqual({m.stored_records for m in measured}, {sum(COUNTS.values())})
        drift = [r for r in result.summary if r["level"] == DRIFT]
        self.assertEqual(len(drift), len(CELLS))
        self.assertTrue(all(r["mean"] == "" and "constant" in r["note"] for r in drift))


class LocalhostRunTests(BenchTestCase):
    network, chain_id = "localhost", 1337

    def test_the_app_node_is_never_reverted(self):
        _, result = self.run_scenario(repetitions=1)
        self.assertNotIn("evm_snapshot", self.provider.methods())
        self.assertEqual({r["evm_snapshots"] for r in result.summary}, {"off"})


class ProbeCountTests(BenchTestCase):
    def probe(self):
        return TxProbe(self.bc, run_id="r")

    def store(self, probe):
        return probe.measure(self.bc.store_inference_call(1, "11" * 32, "22" * 32), op="store")

    def test_counts_are_read_once_then_counted_locally(self):
        probe = self.probe()
        self.assertEqual(probe.count_stored_records(), 16)
        reads = self.provider.methods().count("eth_call")
        self.assertEqual([self.store(probe).stored_records for _ in range(3)], [16, 17, 18])
        self.assertEqual(probe.stored_records, 19)
        self.assertEqual(self.provider.methods().count("eth_call"), reads)

    def test_a_reverted_transaction_adds_nothing(self):
        self.provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0], status=0)
        probe = self.probe()
        probe.count_stored_records()
        self.store(probe)
        self.assertEqual(probe.stored_records, 16)

    def test_unreadable_counts_leave_the_column_empty(self):
        del self.provider.handlers["eth_call"]
        probe = self.probe()
        self.assertIsNone(probe.count_stored_records())
        self.assertIsNone(self.store(probe).stored_records)

    def test_a_block_replaced_since_the_receipt_gets_no_timestamp(self):
        probe = self.probe()
        m = self.store(probe)
        self.provider.blocks[m.block_number] = {"hash": "0x" + "ff" * 32}
        probe.fill_block_timestamps()
        self.assertIsNone(m.block_timestamp)
        self.assertIsNone(m.inclusion_block_s)


class DriftRowTests(unittest.TestCase):
    def test_the_slope_is_in_ms_per_thousand_records(self):
        units = [tx(x, 6.0 + 0.0078 * x) for x in range(0, 3000, 100)]
        row = drift_row(units)
        self.assertAlmostEqual(row["mean"], 7.8, places=6)
        self.assertAlmostEqual(row["sd"], 0.0, places=6)
        self.assertEqual(row["n"], 30)
        self.assertIn("0-2900", row["note"])

    def test_a_constant_state_size_has_no_slope(self):
        row = drift_row([tx(16, 6.0 + i) for i in range(5)])
        self.assertIsNone(row["mean"])
        self.assertIn("constant", row["note"])

    def test_cells_without_transactions_get_no_row(self):
        self.assertIsNone(drift_row([{"total_ms": 1.0}]))

    def test_the_metric_name(self):
        self.assertEqual(DRIFT_METRIC, "inclusion_ms_per_1000_records")


if __name__ == "__main__":
    unittest.main()
