import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from anchor_ml.chain import BlockchainService
from anchor_ml.core.networks import PROFILES
from fake_chain import FakeProject, FakeProvider, fake_web3, receipt, rpc_error
from anchor_ml.measurement.environment import describe_network, rpc_host
from anchor_ml.measurement.finality import FinalityTracker
from anchor_ml.measurement.preflight import check_inference_store, PlannedCall, preflight
from anchor_ml.measurement.probe import TxProbe
from anchor_ml.measurement.transactions import TxMeasurement


def _m(op="register", warmup=False, status="success", **kw):
    base = dict(
        run_id="r1", network="baseSepolia", op=op, iteration=0, warmup=warmup,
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


class DescribeNetworkTests(unittest.TestCase):
    def test_block_time_from_two_headers(self):
        blocks = {n: {"number": n, "timestamp": 1000 + 2 * n, "gasLimit": 30_000_000,
                      "baseFeePerGas": 1_000_000_000} for n in range(0, 11)}
        eth = MagicMock()
        eth.chain_id = 1337
        eth.get_block.side_effect = lambda ident: blocks[10 if ident in ("latest", "safe", "finalized") else ident]
        w3 = SimpleNamespace(eth=eth, client_version="anvil/v1.0.0",
                             net=SimpleNamespace(peer_count=0))
        info = describe_network(w3, PROFILES["baseSepolia"], rpc_url="https://sepolia.base.org",
                                block_sample=5)
        self.assertEqual(info["client_version"], "anvil/v1.0.0")
        self.assertEqual(info["avg_block_time_s"], 2.0)
        self.assertEqual(info["block_sample"], 5)
        self.assertEqual(info["finality_lag_blocks"], 0)
        numbered = [c.args[0] for c in eth.get_block.call_args_list if isinstance(c.args[0], int)]
        self.assertEqual(numbered, [5])  # one extra header, not one per block

    def test_a_dev_node_has_no_block_time(self):
        # Automine: a block per transaction, the header gap is idle time.
        blocks = {n: {"number": n, "timestamp": 1000 + 7 * n, "gasLimit": 30_000_000,
                      "baseFeePerGas": 1_000_000_000} for n in range(0, 11)}
        eth = MagicMock()
        eth.chain_id = 1337
        eth.get_block.side_effect = lambda ident: blocks[10 if isinstance(ident, str) else ident]
        w3 = SimpleNamespace(eth=eth, client_version="anvil/v1.0.0",
                             net=SimpleNamespace(peer_count=0))
        info = describe_network(w3, PROFILES["localhost"], rpc_url="http://127.0.0.1:8545",
                                block_sample=5)
        self.assertEqual(info["network_nodes"], "1")
        self.assertEqual((info["avg_block_time_s"], info["block_sample"]), ("", 0))
        self.assertFalse([c for c in eth.get_block.call_args_list if isinstance(c.args[0], int)])

    def test_rpc_host_strips_key(self):
        self.assertEqual(rpc_host("https://base-sepolia.g.alchemy.com/v2/SECRETKEY"),
                         "base-sepolia.g.alchemy.com")
        self.assertEqual(rpc_host("http://127.0.0.1:8545"), "127.0.0.1:8545")


class ChainTestCase(unittest.TestCase):
    network, chain_id = "bench", 31337

    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy(self.network, self.chain_id)
        self.ctx = self.project.context(self.network)
        self.provider = FakeProvider(chain_id=self.chain_id)
        self.provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0])
        self.bc = BlockchainService(context=self.ctx, web3=fake_web3(self.provider),
                                    sleep=lambda s: None)


class ProbeTests(ChainTestCase):
    def test_instant_networks_stamp_finality_at_inclusion(self):
        probe = TxProbe(self.bc, run_id="r1")
        m = probe.measure(self.bc.store_inference_call(1, "11" * 32, "22" * 32), op="store")
        self.assertEqual(m.status, "success")
        self.assertEqual(m.gas_used, 40_000)
        self.assertEqual(m.safe_source, "instant")
        self.assertEqual(m.finality_ms, m.inclusion_ms)
        self.assertEqual(probe.sent, [m])
        self.assertIsNone(probe.in_flight)

    def test_block_timestamps_are_fetched_after_the_measurement(self):
        probe = TxProbe(self.bc, run_id="r1")
        call = self.bc.store_inference_call(1, "11" * 32, "22" * 32)
        first = probe.measure(call, op="store")
        second = probe.measure(call, op="store")
        # Measuring makes only the app's own calls (signing reads the latest
        # block for fees); the tx's block is looked up afterwards.
        while_measuring = self.provider.methods().count("eth_getBlockByNumber")
        self.assertIsNone(first.block_timestamp)
        probe.fill_block_timestamps()
        self.assertIsNotNone(first.block_timestamp)
        self.assertEqual(first.inclusion_block_s, first.block_timestamp - first.submitted_unix)
        # One lookup per distinct block.
        blocks = {first.block_number, second.block_number}
        self.assertEqual(self.provider.methods().count("eth_getBlockByNumber") - while_measuring,
                         len(blocks))

    def test_tag_networks_hand_the_measurement_to_the_tracker(self):
        self.project.deploy("baseSepolia", 84532)
        provider = FakeProvider()
        provider.handlers["eth_getTransactionReceipt"] = lambda p: receipt(p[0])
        bc = BlockchainService(context=self.project.context("baseSepolia"),
                               web3=fake_web3(provider), sleep=lambda s: None)
        tracker = FinalityTracker(bc.w3, 1.0)
        m = TxProbe(bc, run_id="r1", tracker=tracker).measure(
            bc.store_inference_call(1, "11" * 32, "22" * 32), op="store")
        self.assertIsNone(m.finality_ms)
        self.assertEqual(tracker.pending, 1)

    def test_the_sender_reports_the_hash_after_the_receipt(self):
        events = []
        self.provider.handlers["eth_getTransactionReceipt"] = (
            lambda p: events.append("receipt") or receipt(p[0]))
        probe = TxProbe(self.bc, run_id="r1")
        send = probe.sender(op="storeBatchRoot", iteration=3)
        sent = send(self.bc.store_batch_root_call("11" * 32, 4, 1),
                    lambda tx_hash: events.append(("submitted", tx_hash)))
        self.assertEqual(events, ["receipt", ("submitted", sent.tx_hash)])
        self.assertIs(sent.measurement, probe.sent[0])
        self.assertEqual(sent.measurement.iteration, 3)
        self.assertEqual(int(sent.receipt["blockNumber"]), 101)


class PreflightTests(ChainTestCase):
    def setUp(self):
        super().setUp()
        self.provider.handlers["eth_call"] = lambda p: "0x" + f"{1:064x}"  # hasRole -> true
        self.provider.handlers["eth_getBalance"] = lambda p: hex(10**18)

    def test_cost_estimate_counts_every_planned_transaction(self):
        call = self.bc.store_inference_call(1, "11" * 32, "22" * 32)
        pre = preflight(self.bc, [PlannedCall("storeRecord", call, 5),
                                  PlannedCall("storeRecord", call, 1)])
        self.assertEqual(pre["tx_count"], 6)
        self.assertEqual(pre["gas_estimate"], {"storeRecord": 50_000})
        # Estimated once per label.
        self.assertEqual(self.provider.methods().count("eth_estimateGas"), 1)
        self.assertTrue(pre["sufficient_balance"])

    def test_a_wrong_chain_is_refused(self):
        self.provider.chain_id = 1
        with self.assertRaises(RuntimeError) as caught:
            preflight(self.bc, [])
        self.assertIn("expects 31337", str(caught.exception))


class InferenceStoreCheckTests(ChainTestCase):
    def test_a_store_without_batch_functions_names_the_deploy_command(self):
        self.provider.handlers["eth_getCode"] = lambda p: "0x6080"
        self.provider.handlers["eth_call"] = lambda p: rpc_error("execution reverted", code=3)
        with self.assertRaises(RuntimeError) as caught:
            check_inference_store(self.bc)
        self.assertIn("scripts/deploy.js --network bench", str(caught.exception))

    def test_missing_code_is_refused(self):
        self.provider.handlers["eth_getCode"] = lambda p: "0x"
        with self.assertRaises(RuntimeError):
            check_inference_store(self.bc)

    def test_a_current_store_passes(self):
        self.provider.handlers["eth_getCode"] = lambda p: "0x6080"
        self.provider.handlers["eth_call"] = lambda p: "0x" + f"{0:064x}"
        check_inference_store(self.bc)


if __name__ == "__main__":
    unittest.main()
