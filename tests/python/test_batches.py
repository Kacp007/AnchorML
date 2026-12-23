import json
import unittest
from pathlib import Path
from unittest import mock

from anchor_ml.anchoring.batches import (
    BatchRecordRef,
    SentTransaction,
    anchor_batch,
    build_batch_tree,
    index_records,
    load_batch,
    verify_batched_record,
)
from anchor_ml.chain import BlockchainService, TxReceiptInfo
from anchor_ml.core.hashing import sha256_text
from anchor_ml.integrity.record_salts import salt_record, save_salts
from fake_chain import FakeBatchStore, FakeProject, FakeProvider, fake_web3, rpc_error
from anchor_ml.anchoring.merkle import to_hex


def _texts(k):
    return [(f"query {i}", f"answer {i}") for i in range(k)]


def _records(k):
    return index_records((sha256_text(q), sha256_text(a)) for q, a in _texts(k))


def _files(root: Path):
    return {p for p in root.rglob("*") if p.is_file()}


class BatchTestCase(unittest.TestCase):
    network = "baseSepolia"
    chain_id = 84532

    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy(self.network, self.chain_id)
        self.ctx = self.project.context(self.network)
        self.provider = FakeProvider(self.chain_id)
        self.store = FakeBatchStore(self.provider)
        self.bc = BlockchainService(context=self.ctx, web3=fake_web3(self.provider),
                                    sleep=lambda s: None)
        self.batch_dir = self.ctx.state.batches.primary

    def batch_files(self):
        return sorted(p.name for p in self.batch_dir.glob("*")) if self.batch_dir.is_dir() else []


class AnchorBatchTests(BatchTestCase):
    def test_success_leaves_only_the_batch_file(self):
        records = _records(5)
        anchored = anchor_batch(self.bc, 9, records)

        self.assertEqual(anchored.batch_id, 1)
        self.assertEqual(self.batch_files(), ["batch_1.json"])
        doc = json.loads((self.batch_dir / "batch_1.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["status"], "anchored")
        self.assertEqual(doc["batch_id"], 1)
        self.assertEqual(doc["tx_hash"], self.provider.sent[0])
        self.assertEqual(doc["block_number"], 101)
        self.assertEqual((doc["network"], doc["chain_id"]), ("baseSepolia", self.chain_id))
        self.assertEqual(doc["model_id"], 9)
        self.assertEqual(doc["count"], 5)
        self.assertEqual(doc["root"], anchored.root)
        self.assertEqual(doc["leaves"], [
            {"index": r.index, "input_hash": "0x" + r.input_hash, "output_hash": "0x" + r.output_hash}
            for r in records])
        # What went on chain is the root of exactly these records.
        model_id, root, count = self.store.batches[1]
        self.assertEqual((model_id, count), (9, 5))
        self.assertEqual(root, build_batch_tree(9, records).root)

    def test_batch_files_hold_hashes_never_texts(self):
        anchor_batch(self.bc, 9, _records(3))
        text = (self.batch_dir / "batch_1.json").read_text(encoding="utf-8")
        for query, answer in _texts(3):
            self.assertNotIn(query, text)
            self.assertNotIn(answer, text)

    def test_nothing_is_written_outside_the_network_folder(self):
        before = _files(self.project.root)
        anchor_batch(self.bc, 9, _records(4))
        new = _files(self.project.root) - before
        self.assertEqual({p.parent for p in new}, {self.project.root / "batches" / "baseSepolia"})

    def test_a_failed_send_leaves_the_pending_file_and_no_batch_file(self):
        self.store.send_error = rpc_error("nonce too low", code=-32000)
        records = _records(3)
        with self.assertRaises(Exception):
            anchor_batch(self.bc, 9, records)
        root = to_hex(build_batch_tree(9, records).root)
        self.assertEqual(self.batch_files(), [f"pending_{root[2:]}.json"])
        doc = json.loads((self.batch_dir / f"pending_{root[2:]}.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["status"], "pending")
        self.assertIsNone(doc["tx_hash"])
        self.assertEqual(len(doc["leaves"]), 3)

    def test_the_tx_hash_is_recorded_before_the_receipt_arrives(self):
        seen = {}

        def get_receipt(params):
            pending = next(self.batch_dir.glob("pending_*.json"))
            seen["tx_hash"] = json.loads(pending.read_text(encoding="utf-8"))["tx_hash"]
            return self.provider.receipts.get(params[0])

        self.provider.handlers["eth_getTransactionReceipt"] = get_receipt
        anchor_batch(self.bc, 9, _records(2))
        self.assertEqual(seen["tx_hash"], self.provider.sent[0])

    def test_a_reverted_root_keeps_the_pending_file_marked_reverted(self):
        self.store.revert = True
        with self.assertRaises(RuntimeError):
            anchor_batch(self.bc, 9, _records(2))
        (pending,) = self.batch_dir.glob("pending_*.json")
        doc = json.loads(pending.read_text(encoding="utf-8"))
        self.assertEqual(doc["status"], "reverted")
        self.assertEqual(doc["tx_hash"], self.provider.sent[0])
        self.assertEqual(list(self.batch_dir.glob("batch_*.json")), [])

    def test_malformed_records_are_refused_before_anything_is_written_or_sent(self):
        h = "11" * 32
        bad = [
            [],
            [BatchRecordRef(0, h, h), BatchRecordRef(2, h, h)],
            [BatchRecordRef(0, h, h), BatchRecordRef(0, h, h)],
            [BatchRecordRef(0, h, "not a hash")],
        ]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(ValueError):
                anchor_batch(self.bc, 9, records)
        with self.assertRaises(ValueError):
            anchor_batch(self.bc, 0, _records(1))
        self.assertEqual(self.batch_files(), [])
        self.assertEqual(self.provider.sent, [])

    def test_the_default_sender_reports_gas_and_timing(self):
        anchored = anchor_batch(self.bc, 9, _records(3))
        self.assertIsInstance(anchored.measurement, TxReceiptInfo)
        self.assertEqual(anchored.measurement.gas_used, 151_879)
        self.assertGreaterEqual(anchored.build_ms, 0)

    def test_a_custom_sender_sends_through_the_service_and_its_measurement_is_returned(self):
        calls = []

        def sender(call, on_submitted):
            calls.append(call.fn_name)
            sent = self.bc.sign_and_submit(call)
            receipt, _ = self.bc.wait_for_receipt(sent.tx_hash)
            # Reported late, after the "timed" part: the file still gets it.
            on_submitted(sent.tx_hash)
            return SentTransaction(sent.tx_hash, receipt, measurement="probe")

        anchored = anchor_batch(self.bc, 9, _records(2), sender=sender)
        self.assertEqual(calls, ["storeBatchRoot"])
        self.assertEqual(anchored.measurement, "probe")
        doc = json.loads(anchored.path.read_text(encoding="utf-8"))
        self.assertEqual(doc["tx_hash"], self.provider.sent[0])

    def test_records_may_arrive_in_any_order(self):
        records = _records(4)
        anchored = anchor_batch(self.bc, 9, list(reversed(records)))
        self.assertEqual(anchored.root, to_hex(build_batch_tree(9, records).root))


class VerifyBatchedRecordTests(BatchTestCase):
    def setUp(self):
        super().setUp()
        self.records = _records(10)
        anchor_batch(self.bc, 9, self.records)
        self.batch = load_batch(self.ctx, 1)

    def test_load_batch_reads_the_records_back(self):
        self.assertEqual(self.batch.batch_id, 1)
        self.assertEqual(self.batch.model_id, 9)
        self.assertEqual(self.batch.count, 10)
        self.assertEqual(self.batch.tx_hash, self.provider.sent[0])
        self.assertEqual([r.input_hash for r in self.batch.records],
                         ["0x" + r.input_hash for r in self.records])

    def test_load_batch_without_a_file_names_the_network(self):
        with self.assertRaises(FileNotFoundError) as caught:
            load_batch(self.ctx, 2)
        self.assertIn("baseSepolia", str(caught.exception))

    def test_every_record_verifies_in_the_app_and_on_chain(self):
        for r in self.records:
            with self.subTest(index=r.index):
                result = verify_batched_record(self.bc, self.batch, r.index, r.input_hash, r.output_hash)
                self.assertTrue(result.in_app)
                self.assertTrue(result.on_chain)
                self.assertTrue(result.file_matches_chain)
                self.assertIn(result.proof_length, (3, 4))
                self.assertEqual(result.proof_bytes, 32 * result.proof_length)

    def test_a_changed_answer_fails_both_checks(self):
        r = self.records[3]
        result = verify_batched_record(self.bc, self.batch, 3, r.input_hash, sha256_text("forged"))
        self.assertFalse(result.in_app)
        self.assertFalse(result.on_chain)
        self.assertFalse(result.verified)

    def test_the_app_checks_against_the_chain_root_not_the_file(self):
        model_id, _, count = self.store.batches[1]
        self.store.batches[1] = (model_id, b"\x99" * 32, count)
        r = self.records[0]
        result = verify_batched_record(self.bc, self.batch, 0, r.input_hash, r.output_hash)
        self.assertFalse(result.in_app)
        self.assertFalse(result.file_matches_chain)

    def test_the_app_uses_the_chain_model_id(self):
        _, root, count = self.store.batches[1]
        self.store.batches[1] = (10, root, count)
        r = self.records[0]
        result = verify_batched_record(self.bc, self.batch, 0, r.input_hash, r.output_hash)
        self.assertFalse(result.in_app)
        self.assertFalse(result.on_chain)

    def test_an_index_outside_the_file_is_an_error(self):
        with self.assertRaises(IndexError):
            verify_batched_record(self.bc, self.batch, 10, "11" * 32, "22" * 32)


class VerifyProofCommandTests(BatchTestCase):
    @classmethod
    def setUpClass(cls):
        # Imported here: the CLI pulls in the training and inference stacks.
        from click.testing import CliRunner

        from anchor_ml.cli import app
        from anchor_ml.core.config import Config
        cls.app = app
        cls.runner = CliRunner()
        cls.Config = Config

    def setUp(self):
        super().setUp()
        # Records as the app makes them: salted hashes, salts in the store.
        self.salted = [salt_record(q, a) for q, a in _texts(5)]
        for record in self.salted:
            save_salts(self.ctx.state.record_salts, record, model_id=9)
        anchor_batch(self.bc, 9, [BatchRecordRef(i, r.input_hash, r.output_hash)
                                  for i, r in enumerate(self.salted)])

    def invoke(self, *args):
        with self.Config.using(self.ctx), \
                mock.patch.object(self.app, "activate_network", return_value=self.ctx), \
                mock.patch.object(self.app, "blockchain", return_value=self.bc):
            return self.runner.invoke(self.app.cli, ["verify-proof", *args])

    def test_texts_are_verified_in_the_app_and_on_chain(self):
        result = self.invoke("--batch-id", "1", "--index", "2", "-i", "query 2", "-o", "answer 2")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("in the app:      VERIFIED", result.stdout)
        self.assertIn("on chain:        VERIFIED", result.stdout)

    def test_hashes_are_verified_too(self):
        record = self.salted[4]
        result = self.invoke("--batch-id", "1", "--index", "4",
                             "--input-hash", record.input_hash,
                             "--output-hash", "0x" + record.output_hash)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("on chain:        VERIFIED", result.stdout)

    def test_unsalted_hashes_of_the_texts_fail(self):
        result = self.invoke("--batch-id", "1", "--index", "4",
                             "--input-hash", sha256_text("query 4"),
                             "--output-hash", sha256_text("answer 4"))
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("on chain:        FAILED", result.stdout)

    def test_disclosed_salts_verify_without_the_salt_store(self):
        for path in self.ctx.state.record_salts.glob("salt_*.json"):
            path.unlink()
        salts = self.salted[1].salts
        result = self.invoke("--batch-id", "1", "--index", "1", "-i", "query 1", "-o", "answer 1",
                             "--input-salt", salts.input_hex, "--output-salt", "0x" + salts.output_hex)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("on chain:        VERIFIED", result.stdout)

    def test_a_missing_salt_file_is_a_clear_error(self):
        for path in self.ctx.state.record_salts.glob("salt_*.json"):
            path.unlink()
        result = self.invoke("--batch-id", "1", "--index", "1", "-i", "query 1", "-o", "answer 1")
        self.assertEqual(result.exit_code, 1)
        self.assertIn("No salt file", result.output)
        self.assertNotIn("VERIFIED", result.output)

    def test_one_salt_alone_is_refused(self):
        result = self.invoke("--batch-id", "1", "--index", "1", "-i", "query 1", "-o", "answer 1",
                             "--input-salt", self.salted[1].salts.input_hex)
        self.assertEqual(result.exit_code, 2)
        self.assertIn("both --input-salt and --output-salt", result.output)

    def test_a_wrong_answer_fails_with_exit_code_1(self):
        result = self.invoke("--batch-id", "1", "--index", "2", "-i", "query 2", "-o", "answer 3")
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("in the app:      FAILED", result.stdout)
        self.assertIn("on chain:        FAILED", result.stdout)

    def test_text_and_hash_for_the_same_side_are_refused(self):
        result = self.invoke("--batch-id", "1", "--index", "0", "-i", "query 0",
                             "--input-hash", sha256_text("query 0"), "-o", "answer 0")
        self.assertEqual(result.exit_code, 2)
        self.assertIn("exactly one of --input-text and --input-hash", result.output)

    def test_a_missing_batch_file_is_a_clear_error(self):
        result = self.invoke("--batch-id", "7", "--index", "0", "-i", "q", "-o", "a")
        self.assertEqual(result.exit_code, 1)
        self.assertIn("No batch file for batch 7 on baseSepolia", result.output)


if __name__ == "__main__":
    unittest.main()
