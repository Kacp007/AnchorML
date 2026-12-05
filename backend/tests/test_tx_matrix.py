import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from eth_abi import decode as abi_decode
from eth_account.typed_transactions import TypedTransaction
from hexbytes import HexBytes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.blockchain import BlockchainService
from core.csvio import read_csv
from core.networks import PROFILES
from fake_chain import FakeProject, FakeProvider, fake_web3, receipt, rpc_error
from tx_matrix import (
    RAW_COLUMNS,
    SUMMARY_COLUMNS,
    FinalityTracker,
    MatrixConfig,
    Operation,
    RunResult,
    TxMatrix,
    TxMeasurement,
    build_summary,
    describe_network,
    rpc_host,
    write_results,
)


def _m(op="register", warmup=False, status="success", **kw):
    base = dict(
        run_id="r1", network="sepolia", op=op, iteration=0, warmup=warmup,
        tx_hash="0x01", nonce=0, tx_type=2, status=status,
    )
    base.update(kw)
    return TxMeasurement(**base)


class FakeTags:
    def __init__(self):
        self.tags = {"safe": 0, "finalized": 0}
        self.hashes = {}
        self.fail = {}  # tag -> list of exceptions to raise first

    def get_block(self, ident, full_transactions=False):
        if self.fail.get(ident):
            raise self.fail[ident].pop(0)
        if ident in self.tags:
            return {"number": self.tags[ident]}
        return {"number": ident, "hash": bytes.fromhex(self.hashes.get(ident, "aa"))}


class FinalityTrackerTests(unittest.TestCase):
    def setUp(self):
        self.now = [100.0]
        self.sleeps = []
        self.eth = FakeTags()
        self.tracker = FinalityTracker(
            SimpleNamespace(eth=self.eth), 1.0, clock=lambda: self.now[0],
            sleep=self.sleeps.append,
        )

    def test_stamps_safe_then_final_from_the_tags(self):
        m = _m(block_number=10, block_hash="0xaa", submitted_perf=99.0)
        self.tracker.track(m)
        self.tracker.poll_once()
        self.assertIsNone(m.safe_ms)

        self.eth.tags["safe"] = 10
        self.now[0] = 105.0
        self.tracker.poll_once()
        self.assertAlmostEqual(m.safe_ms, 6000.0)
        self.assertEqual(m.safe_source, "tag")
        self.assertIsNone(m.finality_ms)

        self.eth.tags["finalized"] = 12
        self.now[0] = 199.0
        self.tracker.poll_once()
        self.assertAlmostEqual(m.finality_ms, 100000.0)
        self.assertFalse(m.reorged)
        self.assertEqual(self.tracker.pending, 0)

    def test_safe_derived_from_finalized_is_labelled(self):
        m = _m(block_number=5, block_hash="0xaa", submitted_perf=99.0)
        self.tracker.track(m)
        self.eth.tags["finalized"] = 5
        self.tracker.poll_once()
        self.assertEqual(m.safe_source, "derived_from_finalized")
        self.assertEqual(m.safe_ms, m.finality_ms)

    def test_transient_safe_errors_are_retried_not_fatal(self):
        m = _m(block_number=10, block_hash="0xaa", submitted_perf=99.0)
        self.tracker.track(m)
        self.eth.tags["safe"] = 10
        self.eth.fail["safe"] = [ConnectionError("429 Too Many Requests")] * 2
        self.tracker.poll_once()
        self.assertTrue(self.tracker.safe_supported)
        self.assertEqual(m.safe_source, "tag")
        self.assertEqual(len(self.sleeps), 2)  # backoff between attempts
        self.assertLess(self.sleeps[0], self.sleeps[1])

    def test_a_poll_that_keeps_failing_does_not_disable_safe(self):
        self.tracker.track(_m(block_number=10, block_hash="0xaa", submitted_perf=99.0))
        self.eth.fail["safe"] = [TimeoutError("read timed out")] * 3
        self.tracker.poll_once()
        self.assertTrue(self.tracker.safe_supported)

    def test_unsupported_safe_tag_turns_tracking_off(self):
        m = _m(block_number=10, block_hash="0xaa", submitted_perf=99.0)
        self.tracker.track(m)
        self.eth.fail["safe"] = [ValueError("{'code': -32602, 'message': 'invalid block tag safe'}")]
        self.tracker.poll_once()
        self.assertFalse(self.tracker.safe_supported)
        self.eth.tags["finalized"] = 10
        self.tracker.poll_once()
        self.assertEqual(m.safe_source, "derived_from_finalized")

    def test_detects_reorg(self):
        self.eth.hashes[5] = "bb"
        m = _m(block_number=5, block_hash="0xaa", submitted_perf=99.0)
        self.tracker.track(m)
        self.eth.tags["finalized"] = 5
        self.tracker.poll_once()
        self.assertTrue(m.reorged)

    def test_wait_all_times_out(self):
        self.tracker.track(_m(block_number=50, block_hash="0xaa", submitted_perf=0.0))

        def sleep(_):
            self.now[0] += 10

        self.tracker.sleep = sleep
        self.assertFalse(self.tracker.wait_all(30))


class SummaryAndCsvTests(unittest.TestCase):
    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)

    def _measurements(self):
        ms = [_m(warmup=True, gas_used=999_999, inclusion_ms=1.0)]
        for i, gas in enumerate([100, 110, 120]):
            ms.append(_m(iteration=i, gas_used=gas, inclusion_ms=1000.0 + i,
                         finality_ms=800_000.0, cost_eth=1e-6, safe_ms=1.0,
                         safe_source="tag"))
        ms.append(_m(status="reverted", gas_used=5))
        ms.append(_m(op="store", gas_used=50, inclusion_ms=900.0))
        return ms

    def _summary(self, ms, network, run_id="r1", incomplete=None):
        return build_summary(ms, network, run_id=run_id, iterations=3, warmup=1,
                             started_at="a", finished_at="b", incomplete=incomplete)

    def test_summary_excludes_warmup_and_failed(self):
        network = {"network": "sepolia", "client_version": "Geth/v1", "layer": "L1"}
        rows = self._summary(self._measurements(), network)
        gas = next(r for r in rows if r["op"] == "registerModel" and r["metric"] == "gas_used")
        self.assertEqual(gas["n"], 3)
        self.assertEqual(gas["mean"], 110)
        self.assertEqual(gas["mean_pm_sd"], "110.0 ± 10.0")
        self.assertEqual(gas["client_version"], "Geth/v1")
        safe = next(r for r in rows if r["op"] == "registerModel" and r["metric"] == "safe_ms")
        self.assertEqual(safe["safe_source"], "tag")
        self.assertTrue([r for r in rows if r["op"] == "storeRecord"])

    def test_every_selected_op_gets_rows_even_when_nothing_was_measured(self):
        rows = self._summary([], {"network": "sepolia"}, incomplete="boom")
        self.assertEqual({r["op"] for r in rows}, {"registerModel", "storeRecord"})
        self.assertTrue(all(r["n"] == 0 and r["incomplete"] == "boom" for r in rows))

    def test_runs_append_to_the_network_cumulative_csv(self):
        naming = self.project.context("sepolia").results
        ms = self._measurements()
        for run_id in ("r1", "r2"):
            rows = self._summary(ms, {"network": "sepolia"}, run_id)
            result = write_results(RunResult(run_id=run_id, network={"network": "sepolia"},
                                             measurements=ms, summary=rows), naming)
        self.assertEqual(result.raw_path.name, "sepolia_tx_matrix_r2_raw.csv")
        raw = read_csv(result.raw_path)
        self.assertEqual(list(raw[0]), RAW_COLUMNS)
        self.assertEqual(len(raw), len(ms))
        cumulative = read_csv(naming.tx_matrix_cumulative())
        self.assertEqual(list(cumulative[0]), SUMMARY_COLUMNS)
        self.assertEqual(len(cumulative), 2 * len(rows))

    def test_anvil_and_sepolia_never_share_a_file(self):
        written = []
        for network in ("localhost", "sepolia"):
            naming = self.project.context(network).results
            rows = self._summary(self._measurements(), {"network": network})
            result = write_results(RunResult(run_id="r1", network={"network": network},
                                             measurements=self._measurements(), summary=rows),
                                   naming)
            written.append({result.raw_path, result.summary_path, result.matrix_path})
        self.assertFalse(written[0] & written[1])
        for path in written[0]:
            self.assertTrue(path.name.startswith("localhost_tx_matrix"), path.name)

    def test_aborted_run_is_not_appended_but_records_why(self):
        naming = self.project.context("sepolia").results
        rows = self._summary([], {"network": "sepolia"}, incomplete="interrupted")
        result = write_results(RunResult(run_id="r1", network={"network": "sepolia"},
                                         measurements=[], summary=rows,
                                         aborted="interrupted"), naming)
        self.assertFalse(naming.tx_matrix_cumulative().exists())
        self.assertTrue(result.raw_path.exists())
        self.assertEqual(read_csv(result.summary_path)[0]["incomplete"], "interrupted")


class DescribeNetworkTests(unittest.TestCase):
    def test_block_time_from_two_headers(self):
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
        self.assertEqual(info["block_sample"], 5)
        self.assertEqual(info["finality_lag_blocks"], 0)
        numbered = [c.args[0] for c in eth.get_block.call_args_list if isinstance(c.args[0], int)]
        self.assertEqual(numbered, [5])  # one extra header, not one per block

    def test_rpc_host_strips_key(self):
        self.assertEqual(rpc_host("https://eth-sepolia.g.alchemy.com/v2/SECRETKEY"),
                         "eth-sepolia.g.alchemy.com")
        self.assertEqual(rpc_host("http://127.0.0.1:8545"), "127.0.0.1:8545")


class MatrixRunTests(unittest.TestCase):
    """A whole run against the fake node, local profile (finality = inclusion)."""

    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy("localhost", 1337)
        self.ctx = self.project.context("localhost")
        self.provider = FakeProvider(chain_id=1337)
        self.provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0])
        self.bc = BlockchainService(context=self.ctx, web3=fake_web3(self.provider),
                                    sleep=lambda s: None)

    def _matrix(self, **cfg):
        config = MatrixConfig(iterations=3, warmup=1, ops=[Operation.STORE], model_id=1, **cfg)
        return TxMatrix(self.bc, config, results=self.ctx.results, log=lambda line: None)

    def test_complete_run_appends_to_the_cumulative_csv(self):
        result = self._matrix().run()
        self.assertIsNone(result.aborted)
        self.assertEqual(len(result.measurements), 4)
        self.assertEqual({m.safe_source for m in result.measurements}, {"instant"})
        self.assertEqual(result.matrix_path, self.ctx.results.tx_matrix_cumulative())
        self.assertEqual(result.matrix_path.name, "localhost_tx_matrix.csv")

    def test_an_rpc_error_aborts_without_touching_the_cumulative_csv(self):
        sent = []

        def send(params):
            if len(sent) == 2:
                raise ValueError("nonce too low")
            sent.append(params)
            return "0x" + f"{len(sent):064x}"

        self.provider.handlers["eth_sendRawTransaction"] = send
        result = self._matrix().run()
        self.assertIn("nonce too low", result.aborted)
        self.assertFalse(self.ctx.results.tx_matrix_cumulative().exists())
        self.assertEqual(len(read_csv(result.raw_path)), 2)
        self.assertIn("nonce too low", read_csv(result.summary_path)[0]["incomplete"])

    def test_an_inclusion_timeout_keeps_the_stuck_transaction(self):
        self.provider.handlers["eth_getTransactionReceipt"] = lambda p: None
        result = self._matrix(inclusion_timeout_s=0.01).run()
        self.assertIn("ReceiptTimeout", result.aborted)
        self.assertEqual([m.status for m in result.measurements], ["timeout"])

    def test_a_failing_network_description_aborts_like_any_rpc_error(self):
        self.provider.handlers["eth_getBlockByNumber"] = lambda p: rpc_error("rate limited", code=-32005)
        result = self._matrix().run()
        self.assertIn("rate limited", result.aborted)
        self.assertTrue(result.summary_path.exists())
        self.assertFalse(self.ctx.results.tx_matrix_cumulative().exists())

    def test_every_registered_model_version_is_distinct(self):
        sent = []

        def send(params):
            sent.append(params[0])
            return "0x" + f"{len(sent):064x}"

        self.provider.handlers["eth_sendRawTransaction"] = send
        config = MatrixConfig(iterations=2, warmup=2, ops=[Operation.REGISTER])
        result = TxMatrix(self.bc, config, results=self.ctx.results, log=lambda line: None).run()
        self.assertIsNone(result.aborted)
        versions = []
        for raw in sent:
            data = bytes(TypedTransaction.from_bytes(HexBytes(raw)).as_dict()["data"])
            # registerModel(name, version, ...): the version is the second argument.
            versions.append(abi_decode(["string", "string"], data[4:], strict=False)[1])
        self.assertEqual(len(versions), 4)
        self.assertEqual(len(set(versions)), 4, versions)

    def test_a_finality_timeout_is_written_but_never_appended(self):
        # Sepolia tracks the finalized tag; the fake chain never finalizes
        # block 101, so the run measures everything but cannot complete.
        self.project.deploy("sepolia", 11155111)
        ctx = self.project.context("sepolia")
        provider = FakeProvider(chain_id=11155111)
        provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0])
        bc = BlockchainService(context=ctx, web3=fake_web3(provider), sleep=lambda s: None)
        config = MatrixConfig(iterations=2, warmup=0, ops=[Operation.STORE], model_id=1,
                              finality_timeout_s=0.01)
        result = TxMatrix(bc, config, results=ctx.results, log=lambda line: None).run()
        self.assertIsNone(result.aborted)
        self.assertIn("finality timeout", result.incomplete)
        self.assertEqual(len(read_csv(result.raw_path)), 2)
        self.assertIn("finality timeout", read_csv(result.summary_path)[0]["incomplete"])
        self.assertIsNone(result.matrix_path)
        self.assertFalse(ctx.results.tx_matrix_cumulative().exists())

    def test_rpc_url_keys_never_reach_the_abort_reason(self):
        ctx = self.project.context("localhost", RPC_URL="http://127.0.0.1:8545/key/SECRET99")
        bc = BlockchainService(context=ctx, web3=fake_web3(self.provider), sleep=lambda s: None)

        def send(params):
            raise ConnectionError("cannot reach http://127.0.0.1:8545/key/SECRET99")

        self.provider.handlers["eth_sendRawTransaction"] = send
        config = MatrixConfig(iterations=1, warmup=0, ops=[Operation.STORE], model_id=1)
        result = TxMatrix(bc, config, results=ctx.results, log=lambda line: None).run()
        self.assertNotIn("SECRET99", result.aborted)


if __name__ == "__main__":
    unittest.main()
