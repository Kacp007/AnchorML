import csv
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.blockchain import BlockchainService
from core.networks import PROFILES
from testnet_benchmark import (
    MATRIX_FILE,
    RAW_COLUMNS,
    SUMMARY_COLUMNS,
    FinalityTracker,
    RunResult,
    TxMeasurement,
    build_summary,
    describe_network,
    format_pm,
    percentile,
    rpc_host,
    summarize,
    write_results,
)


def _m(op="register", warmup=False, status="success", **kw):
    base = dict(
        run_id="r1", network="sepolia", op=op, iteration=0, warmup=warmup,
        tx_hash="0x01", nonce=0, tx_type=2, status=status,
    )
    base.update(kw)
    return TxMeasurement(**base)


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

    def test_percentile_matches_generic_formula(self):
        data = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
        self.assertAlmostEqual(percentile(data, 95), 7.5)  # numpy default
        self.assertAlmostEqual(percentile(data, 50), statistics.median(data))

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

    def test_rpc_host_strips_key(self):
        self.assertEqual(
            rpc_host("https://eth-sepolia.g.alchemy.com/v2/SECRETKEY"),
            "eth-sepolia.g.alchemy.com",
        )
        self.assertEqual(rpc_host("http://127.0.0.1:8545"), "127.0.0.1:8545")


class FakeEth:
    def __init__(self):
        self.tags = {"safe": 0, "finalized": 0}
        self.hashes = {}

    def get_block(self, ident, full_transactions=False):
        if ident in self.tags:
            return {"number": self.tags[ident]}
        return {"number": ident, "hash": bytes.fromhex(self.hashes.get(ident, "aa"))}


class FinalityTrackerTests(unittest.TestCase):
    def setUp(self):
        self.now = [100.0]
        self.eth = FakeEth()
        self.tracker = FinalityTracker(
            SimpleNamespace(eth=self.eth), 1.0, clock=lambda: self.now[0],
            sleep=lambda s: None,
        )

    def test_stamps_safe_then_final(self):
        m = _m(block_number=10, block_hash="0xaa", submitted_perf=99.0)
        self.tracker.track(m)
        self.tracker.poll_once()
        self.assertIsNone(m.safe_ms)

        self.eth.tags["safe"] = 10
        self.now[0] = 105.0
        self.tracker.poll_once()
        self.assertAlmostEqual(m.safe_ms, 6000.0)
        self.assertIsNone(m.finality_ms)

        self.eth.tags["finalized"] = 12
        self.now[0] = 199.0
        self.tracker.poll_once()
        self.assertAlmostEqual(m.finality_ms, 100000.0)
        self.assertFalse(m.reorged)
        self.assertEqual(self.tracker.pending, 0)

    def test_detects_reorg(self):
        self.eth.hashes[5] = "bb"
        m = _m(block_number=5, block_hash="0xaa", submitted_perf=99.0)
        self.tracker.track(m)
        self.eth.tags["finalized"] = 5
        self.tracker.poll_once()
        self.assertTrue(m.reorged)

    def test_wait_all_times_out(self):
        m = _m(block_number=50, block_hash="0xaa", submitted_perf=0.0)
        self.tracker.track(m)

        def sleep(_):
            self.now[0] += 10

        self.tracker.sleep = sleep
        self.assertFalse(self.tracker.wait_all(30))


class SummaryAndCsvTests(unittest.TestCase):
    def _measurements(self):
        ms = [_m(warmup=True, gas_used=999_999, inclusion_ms=1.0)]
        for i, gas in enumerate([100, 110, 120]):
            ms.append(_m(iteration=i, gas_used=gas, inclusion_ms=1000.0 + i,
                         finality_ms=800_000.0, cost_eth=1e-6))
        ms.append(_m(status="reverted", gas_used=5))
        ms.append(_m(op="store", gas_used=50, inclusion_ms=900.0))
        return ms

    def test_summary_excludes_warmup_and_failed(self):
        network = {"network": "sepolia", "client_version": "Geth/v1", "layer": "L1"}
        rows = build_summary(
            self._measurements(), network, run_id="r1", iterations=3, warmup=1,
            started_at="a", finished_at="b",
        )
        gas = next(r for r in rows if r["op"] == "registerModel" and r["metric"] == "gas_used")
        self.assertEqual(gas["n"], 3)
        self.assertEqual(gas["mean"], 110)
        self.assertEqual(gas["mean_pm_sd"], "110.0 ± 10.0")
        self.assertEqual(gas["client_version"], "Geth/v1")
        self.assertEqual(gas["layer"], "L1")
        store = [r for r in rows if r["op"] == "storeRecord"]
        self.assertTrue(store)

    def test_write_results_creates_csvs_and_appends_matrix(self):
        network = {"network": "sepolia"}
        ms = self._measurements()
        rows = build_summary(ms, network, run_id="r1", iterations=3, warmup=1,
                             started_at="a", finished_at="b")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for run_id in ("r1", "r2"):
                result = RunResult(run_id=run_id, network=network,
                                   measurements=ms, summary=rows)
                write_results(result, out)
            with open(result.raw_path, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, RAW_COLUMNS)
                raw = list(reader)
            self.assertEqual(len(raw), len(ms))
            self.assertNotIn("submitted_perf", RAW_COLUMNS)
            with open(out / MATRIX_FILE, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, SUMMARY_COLUMNS)
                self.assertEqual(len(list(reader)), 2 * len(rows))

    def test_aborted_run_is_not_appended(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = RunResult(run_id="r1", network={"network": "x"},
                               measurements=[], summary=[{"op": "a"}],
                               aborted="interrupted")
            write_results(result, Path(tmp))
            self.assertFalse((Path(tmp) / MATRIX_FILE).exists())
            self.assertTrue(result.raw_path.exists())


class DescribeNetworkTests(unittest.TestCase):
    def test_local_profile_description(self):
        blocks = {n: {"number": n, "timestamp": 1000 + 2 * n, "gasLimit": 30_000_000,
                      "baseFeePerGas": 1_000_000_000} for n in range(0, 11)}
        eth = MagicMock()
        eth.chain_id = 1337
        eth.get_block.side_effect = lambda ident: blocks[10 if ident in ("latest", "safe", "finalized") else ident]
        w3 = SimpleNamespace(eth=eth, client_version="anvil/v1.0.0",
                             net=SimpleNamespace(peer_count=0))
        info = describe_network(w3, PROFILES["localhost"], rpc_url="http://127.0.0.1:8545",
                                block_sample=5)
        self.assertEqual(info["client_version"], "anvil/v1.0.0")
        self.assertEqual(info["network_nodes"], "1")
        self.assertEqual(info["avg_block_time_s"], 2.0)
        self.assertEqual(info["finality_lag_blocks"], 0)
        self.assertEqual(info["base_fee_gwei_start"], 1.0)


class CollectEventsTests(unittest.TestCase):
    def test_uses_get_logs_in_chunks(self):
        bc = BlockchainService.__new__(BlockchainService)
        calls = []

        def event_factory(kind):
            def make():
                ev = MagicMock()

                def get_logs(from_block, to_block):
                    calls.append((kind, from_block, to_block))
                    if kind == "model" and from_block == 0:
                        return [{"blockNumber": 3, "transactionIndex": 0, "logIndex": 0,
                                 "transactionHash": bytes.fromhex("ab" * 32),
                                 "args": {"modelId": 1, "modelName": "m"}}]
                    return []

                ev.get_logs.side_effect = get_logs
                return ev
            return make

        bc.registry = SimpleNamespace(events=SimpleNamespace(ModelRegistered=event_factory("model")))
        bc.inference = SimpleNamespace(events=SimpleNamespace(RecordStored=event_factory("inference")))
        bc.audit = None
        out = bc.collect_chain_events(0, BlockchainService.LOG_CHUNK_BLOCKS + 10)
        self.assertEqual(list(out), [3])
        self.assertEqual(out[3][0]["kind"], "model")
        self.assertTrue(out[3][0]["tx_hash"].startswith("0x"))
        model_calls = [c for c in calls if c[0] == "model"]
        self.assertEqual(len(model_calls), 2)  # two chunks


if __name__ == "__main__":
    unittest.main()
