import unittest

import requests
from eth_abi import decode as abi_decode
from eth_abi import encode
from web3 import Web3

from anchor_ml.chain import (
    BlockchainService,
    ReceiptTimeout,
    TransactionWouldRevert,
    receipt_cost,
    wait_for_receipt,
)
from anchor_ml.core.context import MissingDeploymentError
from anchor_ml.chain.service import _is_range_refusal
from anchor_ml.chain.wallet import WalletIdentity
from fake_chain import (
    ADDRESSES, FakeProject, FakeProvider, batch_root_log, fake_web3, receipt, rpc_error,
)

H1 = "0x" + "11" * 32
H2 = "0x" + "22" * 32


def _custom_error(signature: str, types, values) -> str:
    selector = Web3.keccak(text=signature)[:4]
    return "0x" + (selector + encode(types, values)).hex()


def _error_string(reason: str) -> str:
    return _custom_error("Error(string)", ["string"], [reason])


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} Client Error for url: https://rpc.example/v2/key429", response=response)


class ServiceTestCase(unittest.TestCase):
    network = "baseSepolia"
    chain_id = 84532

    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy(self.network, self.chain_id, deploy_block=50)
        self.provider = FakeProvider(self.chain_id)

    def service(self, **kwargs):
        ctx = kwargs.pop("context", None) or self.project.context(self.network)
        return BlockchainService(context=ctx, web3=fake_web3(self.provider),
                                 sleep=lambda s: None, **kwargs)


class ConstructionTests(ServiceTestCase):
    def test_missing_deployment_is_a_clear_error(self):
        ctx = self.project.context("bench")  # never deployed in this project
        with self.assertRaises(MissingDeploymentError) as caught:
            BlockchainService(context=ctx, web3=fake_web3(self.provider))
        self.assertIn("--network bench", str(caught.exception))

    def test_public_network_without_key_is_refused(self):
        ctx = self.project.context(self.network, TESTNET_PRIVATE_KEY="")
        with self.assertRaises(ValueError):
            BlockchainService(context=ctx, web3=fake_web3(self.provider))

    def test_service_reads_addresses_from_its_context(self):
        bc = self.service()
        self.assertEqual(bc.inference.address.lower(), ADDRESSES["InferenceStore"])
        self.assertEqual(bc.profile.key, "baseSepolia")

    def test_wallet_identity_needs_no_key(self):
        wallet = WalletIdentity.external(address="0x" + "cd" * 20, provider="metamask")
        ctx = self.project.context(self.network, TESTNET_PRIVATE_KEY="")
        bc = self.service(context=ctx, wallet=wallet)
        with self.assertRaises(RuntimeError):
            bc.store_inference(1, H1, H2)


class RevertPrecheckTests(ServiceTestCase):
    def test_custom_error_is_decoded_and_nothing_is_sent(self):
        bc = self.service()
        data = _custom_error("AuditorRoleRequired(address)", ["address"], [bc.address])
        self.provider.gas_estimate = rpc_error("execution reverted", data)
        with self.assertRaises(TransactionWouldRevert) as caught:
            bc.store_inference(1, H1, H2)
        self.assertIn("AuditorRoleRequired", str(caught.exception))
        self.assertIn(bc.address.lower(), str(caught.exception).lower())
        self.assertNotIn("eth_sendRawTransaction", self.provider.methods())

    def test_revert_string_is_reported(self):
        bc = self.service()
        self.provider.gas_estimate = rpc_error(
            "execution reverted: Model ID cannot be empty",
            _error_string("Model ID cannot be empty"))
        with self.assertRaises(TransactionWouldRevert) as caught:
            bc.store_inference(1, H1, H2)
        self.assertIn("Model ID cannot be empty", caught.exception.reason)
        self.assertNotIn("eth_sendRawTransaction", self.provider.methods())

    def test_wallet_transaction_is_prechecked_too(self):
        wallet = WalletIdentity.external(address="0x" + "cd" * 20, provider="metamask")
        bc = self.service(wallet=wallet)
        self.provider.gas_estimate = rpc_error(
            "execution reverted",
            _custom_error("AuditorRoleRequired(address)", ["address"], [wallet.address]))
        with self.assertRaises(TransactionWouldRevert):
            bc.build_store_inference_transaction(1, H1, H2)


class WalletBuilderTests(ServiceTestCase):
    def test_leaves_nonce_and_fees_to_the_wallet(self):
        wallet = WalletIdentity.external(address="0x" + "cd" * 20, provider="metamask")
        bc = self.service(wallet=wallet)
        tx = bc.build_store_inference_transaction(1, H1, H2)
        self.assertEqual(tx["to"].lower(), ADDRESSES["InferenceStore"])
        self.assertEqual(tx["from"].lower(), wallet.address.lower())
        self.assertEqual(tx["chainId"], self.chain_id)
        self.assertTrue(tx["data"].startswith("0x"))
        for absent in ("nonce", "maxFeePerGas", "gasPrice"):
            self.assertNotIn(absent, tx)
        methods = self.provider.methods()
        self.assertIn("eth_estimateGas", methods)
        for unused in ("eth_getTransactionCount", "eth_maxPriorityFeePerGas", "eth_gasPrice"):
            self.assertNotIn(unused, methods)


class FeeTests(ServiceTestCase):
    def test_eip1559_fields_when_the_chain_has_a_base_fee(self):
        fees = self.service().fee_fields()
        self.assertEqual(fees["maxPriorityFeePerGas"], 2 * 10**9)
        self.assertEqual(fees["maxFeePerGas"], 2 * 10**9 + 2 * 10**9)

    def test_legacy_gas_price_without_a_base_fee(self):
        self.provider.base_fee = None
        self.assertEqual(self.service().fee_fields(), {"gasPrice": 3 * 10**9})


class ReceiptCostTests(unittest.TestCase):
    def test_execution_cost(self):
        cost = receipt_cost({"gasUsed": 100, "effectiveGasPrice": 7})
        self.assertEqual((cost.execution_cost_wei, cost.l1_fee_wei, cost.total_cost_wei),
                         (700, None, 700))

    def test_l1_data_fee_is_added(self):
        cost = receipt_cost({"gasUsed": 100, "effectiveGasPrice": 7, "l1Fee": "0x10",
                             "l1GasUsed": "0x5"})
        self.assertEqual((cost.l1_fee_wei, cost.l1_gas_used, cost.total_cost_wei), (16, 5, 716))

    def test_missing_effective_price_is_unknown_not_guessed(self):
        cost = receipt_cost({"gasUsed": 100})
        self.assertIsNone(cost.effective_gas_price_wei)
        self.assertIsNone(cost.total_cost_wei)


class ReceiptWaiterTests(unittest.TestCase):
    def test_times_out(self):
        provider = FakeProvider()
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds

        with self.assertRaises(ReceiptTimeout):
            wait_for_receipt(fake_web3(provider), H1, timeout_s=1.0, poll_s=0.25,
                             clock=lambda: now[0], sleep=sleep)
        polls = provider.methods().count("eth_getTransactionReceipt")
        self.assertGreaterEqual(polls, 4)

    def test_returns_the_receipt_and_when_it_was_seen(self):
        provider = FakeProvider()
        provider.receipts[H1] = receipt(H1, block=7)
        got, seen = wait_for_receipt(fake_web3(provider), H1, timeout_s=5, poll_s=1,
                                     clock=lambda: 42.0, sleep=lambda s: None)
        self.assertEqual(got["blockNumber"], 7)
        self.assertEqual(seen, 42.0)


class DirectSendTests(ServiceTestCase):
    def test_store_inference_sends_and_reports_cost(self):
        bc = self.service()
        self.provider.handlers["eth_getTransactionReceipt"] = (
            lambda params: receipt(params[0], gas_used=40_000, effective_gas_price=10,
                                   l1Fee="0x64"))
        self.provider.handlers["eth_call"] = lambda params: "0x" + f"{3:064x}"
        result = bc.store_inference(1, H1, H2)
        info = result["receipt"]
        self.assertEqual(info.gas_used, 40_000)
        self.assertEqual(info.tx_cost_wei, 400_100)
        self.assertEqual(info.l1_fee_wei, 100)
        self.assertEqual(self.provider.methods().count("eth_sendRawTransaction"), 1)
        self.assertEqual(result["record_id"], 3)

    def test_reverted_receipt_raises(self):
        bc = self.service()
        self.provider.handlers["eth_getTransactionReceipt"] = (
            lambda params: receipt(params[0], status=0))
        with self.assertRaises(RuntimeError):
            bc.store_inference(1, H1, H2)


def _log(block, tx_hash, record_id=1):
    topic0 = Web3.keccak(text="RecordStored(uint256,uint256)").hex()
    return {
        "address": ADDRESSES["InferenceStore"], "blockNumber": hex(block),
        "blockHash": "0x" + f"{block:064x}", "transactionHash": tx_hash,
        "transactionIndex": "0x0", "logIndex": "0x0", "removed": False,
        "topics": ["0x" + topic0.removeprefix("0x"), "0x" + f"{record_id:064x}"],
        "data": "0x" + f"{1:064x}",
    }


def _selector(signature: str) -> str:
    return "0x" + Web3.keccak(text=signature)[:4].hex()


class BatchAnchoringTests(ServiceTestCase):
    STORE_SIG = "storeBatchRoot(bytes32,uint256,uint256)"
    VERIFY_SIG = "verifyBatchRecord(uint256,uint256,bytes32,bytes32,bytes32[])"

    def _calldata(self, method):
        return [params[0].get("data") or params[0].get("input")
                for name, params in self.provider.calls if name == method]

    def test_store_batch_root_sends_and_returns_the_batch_id_from_its_event(self):
        bc = self.service()
        self.provider.handlers["eth_getTransactionReceipt"] = (
            lambda params: receipt(params[0], logs=[batch_root_log(params[0])]))
        result = bc.store_batch_root(H1, 4, 9)
        self.assertEqual(result["batch_id"], 5)
        self.assertEqual(self.provider.methods().count("eth_sendRawTransaction"), 1)
        # The id came from the event, not from reading the counter.
        self.assertNotIn("eth_call", self.provider.methods())
        data = self._calldata("eth_estimateGas")[0]
        self.assertTrue(data.startswith(_selector(self.STORE_SIG)))
        self.assertEqual(data[10:],
                         encode(["bytes32", "uint256", "uint256"], [bytes.fromhex(H1[2:]), 4, 9]).hex())

    def test_a_reverting_batch_root_is_refused_before_sending(self):
        bc = self.service()
        self.provider.gas_estimate = rpc_error(
            "execution reverted: Batch cannot be empty", _error_string("Batch cannot be empty"))
        with self.assertRaises(TransactionWouldRevert) as caught:
            bc.store_batch_root(H1, 0, 9)
        self.assertIn("Batch cannot be empty", caught.exception.reason)
        self.assertEqual(caught.exception.function, "storeBatchRoot")
        self.assertNotIn("eth_sendRawTransaction", self.provider.methods())

    def test_batch_root_wallet_transaction_leaves_nonce_to_the_wallet(self):
        bc = self.service()
        tx = bc.build_store_batch_root_transaction(H1, 4, 9)
        self.assertEqual(tx["to"].lower(), ADDRESSES["InferenceStore"].lower())
        self.assertTrue(tx["data"].startswith(_selector(self.STORE_SIG)))
        self.assertNotIn("nonce", tx)

    def test_verify_batch_record_is_a_free_call(self):
        bc = self.service()
        self.provider.handlers["eth_call"] = lambda params: "0x" + f"{1:064x}"
        proof = [H2, "0x" + "33" * 32]
        self.assertTrue(bc.verify_batch_record(5, 2, H1, H2, proof))
        self.assertNotIn("eth_sendRawTransaction", self.provider.methods())
        data = self._calldata("eth_call")[0]
        self.assertTrue(data.startswith(_selector(self.VERIFY_SIG)))
        args = abi_decode(["uint256", "uint256", "bytes32", "bytes32", "bytes32[]"],
                          bytes.fromhex(data[10:]))
        self.assertEqual(args[:2], (5, 2))
        self.assertEqual([("0x" + h.hex()) for h in args[4]], proof)

    def test_verify_batch_record_accepts_bare_hex_hashes(self):
        bc = self.service()
        self.provider.handlers["eth_call"] = lambda params: "0x" + f"{0:064x}"
        self.assertFalse(bc.verify_batch_record(5, 0, H1[2:], H2[2:], []))

    def test_get_batch_decodes_the_record(self):
        bc = self.service()
        submitter = "0x" + "ab" * 20
        self.provider.handlers["eth_call"] = lambda params: "0x" + encode(
            ["address", "uint64", "uint256", "bytes32", "uint256"],
            [submitter, 1_700_000_000, 9, bytes.fromhex(H1[2:]), 4]).hex()
        batch = bc.get_batch(5)
        self.assertEqual(batch.batch_id, 5)
        self.assertEqual(batch.submitter.lower(), submitter)
        self.assertEqual(batch.model_id, 9)
        self.assertEqual(batch.root, H1[2:])
        self.assertEqual(batch.count, 4)

    def test_batch_events_are_decoded(self):
        bc = self.service()
        self.provider.handlers["eth_getLogs"] = lambda params: [batch_root_log(H2, block=60)]
        result = bc.collect_chain_events(50, 100)
        event = result.by_block[60][0]
        self.assertEqual(event["kind"], "batch")
        self.assertIn("#5", event["label"])
        self.assertEqual(event["args"]["count"], 4)


class EventFetchTests(ServiceTestCase):
    def test_chunks_are_clamped_to_the_deploy_block(self):
        bc = self.service()
        ranges = []

        def get_logs(params):
            f = params[0]
            ranges.append((int(f["fromBlock"], 16), int(f["toBlock"], 16)))
            return []

        self.provider.handlers["eth_getLogs"] = get_logs
        result = bc.collect_chain_events(0, 50 + bc.LOG_CHUNK_BLOCKS + 10)
        self.assertEqual(result.failed_ranges, [])
        self.assertTrue(all(start >= 50 for start, _ in ranges))
        self.assertEqual(min(start for start, _ in ranges), 50)

    def test_failed_ranges_are_retried_then_reported(self):
        bc = self.service()
        attempts = {}

        def get_logs(params):
            f = params[0]
            start = int(f["fromBlock"], 16)
            attempts[start] = attempts.get(start, 0) + 1
            if start == 50:
                raise ConnectionError("429 Too Many Requests")
            return []

        self.provider.handlers["eth_getLogs"] = get_logs
        result = bc.collect_chain_events(50, 50 + bc.LOG_CHUNK_BLOCKS + 10)
        self.assertEqual(result.failed_ranges, [(50, 50 + bc.LOG_CHUNK_BLOCKS - 1)])
        self.assertEqual(attempts[50], bc.LOG_RETRIES)
        self.assertEqual(attempts[50 + bc.LOG_CHUNK_BLOCKS], 1)

    def _scan(self, refuse, start=50, blocks=1000):
        """Scan *blocks* blocks; *refuse(width)* returns an error or None."""
        sleeps, served, calls = [], [], []
        bc = BlockchainService(context=self.project.context(self.network),
                               web3=fake_web3(self.provider), sleep=sleeps.append)

        def get_logs(params):
            f = params[0]
            low, high = int(f["fromBlock"], 16), int(f["toBlock"], 16)
            calls.append((low, high))
            error = refuse(high - low + 1)
            if error is not None:
                raise error
            served.append((low, high))
            return []

        self.provider.handlers["eth_getLogs"] = get_logs
        result = bc.collect_chain_events(start, start + blocks - 1)
        return result, served, calls, sleeps

    def assertTiles(self, served, start, end):
        self.assertEqual(served[0][0], start)
        self.assertEqual(served[-1][1], end)
        for (_, high), (low, _) in zip(served, served[1:]):
            self.assertEqual(low, high + 1)

    def test_a_refused_range_is_halved_and_the_width_kept(self):
        result, served, calls, sleeps = self._scan(
            lambda width: _http_error(400) if width > 10 else None)
        self.assertEqual(result.failed_ranges, [])
        self.assertTiles(served, 50, 1049)
        self.assertEqual({high - low + 1 for low, high in served[:-1]}, {7})  # 500 -> ... -> 7
        self.assertEqual(len(calls) - len(served), 6)  # six refusals, then the width sticks
        self.assertEqual(sleeps, [])

    def test_a_payload_too_large_answer_narrows_too(self):
        result, served, _, _ = self._scan(lambda width: _http_error(413) if width > 200 else None)
        self.assertEqual(result.failed_ranges, [])
        self.assertTiles(served, 50, 1049)
        self.assertEqual(served[0], (50, 174))  # 500 -> 250 -> 125

    def test_json_rpc_range_errors_narrow_too(self):
        message = ("{'code': -32602, 'message': 'Under the Free tier plan, you can make "
                   "eth_getLogs requests with up to a 10 block range.'}")
        result, served, _, _ = self._scan(lambda width: ValueError(message) if width > 10 else None)
        self.assertEqual(result.failed_ranges, [])
        self.assertTiles(served, 50, 1049)

    def test_rate_limits_keep_the_width_and_back_off(self):
        refusals = iter([_http_error(429)])
        result, served, _, sleeps = self._scan(lambda width: next(refusals, None))
        self.assertEqual(result.failed_ranges, [])
        self.assertEqual(served, [(50, 549), (550, 1049)])
        self.assertEqual(sleeps, [BlockchainService.LOG_RETRY_BACKOFF_S])

    def test_a_refused_single_block_fails_the_rest_of_the_range(self):
        result, served, calls, _ = self._scan(lambda width: _http_error(400))
        self.assertEqual(served, [])
        self.assertEqual(result.failed_ranges, [(50, 1049)])
        self.assertEqual([high - low + 1 for low, high in calls], [500, 250, 125, 62, 31, 15, 7, 3, 1])

    def test_range_refusals_are_told_from_rate_limits(self):
        self.assertTrue(_is_range_refusal(_http_error(400)))
        self.assertTrue(_is_range_refusal(_http_error(413)))
        self.assertFalse(_is_range_refusal(_http_error(429)))
        self.assertFalse(_is_range_refusal(_http_error(503)))
        self.assertFalse(_is_range_refusal(ConnectionError("429 Too Many Requests")))
        self.assertFalse(_is_range_refusal(ValueError("rate limit exceeded for this block range")))
        self.assertTrue(_is_range_refusal(ValueError("query returned more than 10000 results")))
        self.assertFalse(_is_range_refusal(TimeoutError("read timed out")))

    def test_events_are_decoded_by_block(self):
        bc = self.service()
        self.provider.handlers["eth_getLogs"] = lambda params: [_log(60, H1)]
        result = bc.collect_chain_events(50, 100)
        self.assertEqual(list(result.by_block), [60])
        self.assertEqual(result.by_block[60][0]["kind"], "inference")


class FindSentTransactionTests(ServiceTestCase):
    def setUp(self):
        super().setUp()
        self.wallet = WalletIdentity.external(address="0x" + "cd" * 20, provider="metamask")
        self.bc = self.service(wallet=self.wallet)
        self.tx = self.bc.build_store_inference_transaction(1, H1, H2)

    def _mine(self, block, tx_hash):
        self.provider.transactions[tx_hash] = {
            "hash": tx_hash, "from": self.wallet.address, "to": ADDRESSES["InferenceStore"],
            "input": self.tx["data"], "blockNumber": hex(block), "nonce": "0x0",
            "value": "0x0", "gas": "0x0", "gasPrice": "0x0", "type": "0x0",
            "blockHash": "0x" + f"{block:064x}", "transactionIndex": "0x0",
            "v": "0x0", "r": "0x0", "s": "0x0",
        }

    def test_matches_a_transaction_mined_after_the_prompt(self):
        self._mine(95, H1)
        self.provider.handlers["eth_getLogs"] = lambda params: [
            _log(95, H1)] if int(params[0]["fromBlock"], 16) <= 95 else []
        self.assertEqual(self.bc.find_sent_transaction(self.tx, after_block=90), H1)

    def test_never_matches_a_transaction_mined_before_the_prompt(self):
        self._mine(80, H1)  # an identical earlier inference
        self.provider.handlers["eth_getLogs"] = lambda params: [_log(80, H1)]
        self.assertIsNone(self.bc.find_sent_transaction(self.tx, after_block=90))
        queried = [c[1][0] for c in self.provider.calls if c[0] == "eth_getLogs"]
        self.assertTrue(all(int(f["fromBlock"], 16) > 90 for f in queried))

    def test_never_matches_a_transaction_in_the_block_the_prompt_opened_on(self):
        # The prompt records the latest block, so anything already in it was
        # mined before the prompt: on Anvil an identical earlier write sits
        # exactly there, and a rejected repeat must not look confirmed.
        self._mine(90, H1)
        self.provider.handlers["eth_getLogs"] = lambda params: [_log(90, H1)]
        self.assertIsNone(self.bc.find_sent_transaction(self.tx, after_block=90))


if __name__ == "__main__":
    unittest.main()
