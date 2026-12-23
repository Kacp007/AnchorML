import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from anchor_ml.core.context import StateDir
from anchor_ml.core.hashing import sha256_salted_text, sha256_text
from anchor_ml.inference import InferenceService
from anchor_ml.integrity.record_salts import RecordSalts, SaltNotFound, find_salts


class FakeBackend:
    def __init__(self, answer="positive"):
        self.answer = answer
        self.calls = []

    def infer(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return self.answer


class SaltStoreCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.salts = StateDir(Path(tmp.name), "bench")

    def service(self, blockchain=None, **backends):
        svc = InferenceService(blockchain_service=blockchain, salt_store=self.salts)
        svc._backend_cache.update(backends)
        return svc


def service(blockchain=None, **backends):
    svc = InferenceService(blockchain_service=blockchain)
    svc._backend_cache.update(backends)
    return svc


class InferTests(unittest.TestCase):
    def test_infer_returns_the_answer_only(self):
        fake = FakeBackend("negative")
        svc = service(huggingface=fake)
        self.assertEqual(svc.infer("q", hf_model_id="some/model"), "negative")
        self.assertEqual(fake.calls, [("q", {"hf_model_id": "some/model", "openai_model": None})])

    def test_a_local_joblib_file_goes_to_the_sklearn_backend(self):
        fake = FakeBackend()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m_v1.0.0.joblib"
            path.write_bytes(b"x")
            self.assertEqual(service(sklearn=fake).infer(
                "q", backend="local", local_model_path=str(path)), "positive")
        self.assertEqual(fake.calls, [("q", {"model_path": str(path)})])


class RunTests(SaltStoreCase):
    def test_run_salts_both_texts_and_stores_the_record(self):
        chain = mock.Mock()
        chain.store_inference.return_value = {"tx_hash": "0xabc", "record_id": 12}
        result = self.service(chain, huggingface=FakeBackend("yes")).run("query?", model_id=5)
        self.assertEqual((result.question, result.answer), ("query?", "yes"))
        salts = RecordSalts.from_hex(result.input_salt, result.output_salt)
        self.assertNotEqual(salts.input_salt, salts.output_salt)
        self.assertEqual(result.input_hash, sha256_salted_text(salts.input_salt, "query?"))
        self.assertEqual(result.output_hash, sha256_salted_text(salts.output_salt, "yes"))
        self.assertNotEqual(result.output_hash, sha256_text("yes"))
        self.assertEqual((result.tx_hash, result.record_id), ("0xabc", 12))
        chain.store_inference.assert_called_once_with(5, result.input_hash, result.output_hash)

    def test_the_salt_file_exists_before_the_record_is_sent(self):
        chain = mock.Mock()
        seen = []

        def store(model_id, input_hash, output_hash):
            seen.append(find_salts(self.salts, input_hash))
            return {"tx_hash": "0xabc", "record_id": 1}

        chain.store_inference.side_effect = store
        result = self.service(chain, huggingface=FakeBackend()).run("q", model_id=2)
        self.assertEqual(seen, [RecordSalts.from_hex(result.input_salt, result.output_salt)])

    def test_the_salt_file_holds_no_texts(self):
        result = self.service(None, huggingface=FakeBackend("secret answer")).run(
            "secret question", model_id=3, store_on_chain=False)
        (path,) = self.salts.glob("salt_*.json")
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("secret", text)
        doc = json.loads(text)
        self.assertEqual((doc["input_hash"], doc["model_id"]), (result.input_hash, 3))

    def test_run_without_storing_still_keeps_the_salts(self):
        # The app's wallet path signs the record after run() returns.
        chain = mock.Mock()
        result = self.service(chain, huggingface=FakeBackend()).run("q", store_on_chain=False)
        chain.store_inference.assert_not_called()
        self.assertIsNone(result.tx_hash)
        self.assertIsNone(result.record_id)
        self.assertIsNotNone(find_salts(self.salts, result.input_hash))

    def test_the_same_texts_hash_differently_every_time(self):
        svc = self.service(None, huggingface=FakeBackend())
        a, b = (svc.run("q", store_on_chain=False) for _ in range(2))
        self.assertNotEqual(a.input_hash, b.input_hash)
        self.assertNotEqual(a.output_hash, b.output_hash)

    def test_run_passes_the_backend_options_through(self):
        fake = FakeBackend()
        self.service(None, openai=fake).run("q", backend="openai", openai_model="gpt-x")
        self.assertEqual(fake.calls[0][1]["openai_model"], "gpt-x")


class VerifyTests(SaltStoreCase):
    def anchored(self, query="q", answer="a"):
        """A chain that holds the record run() anchored, verifying like the contract."""
        chain = mock.Mock()
        chain.store_inference.return_value = {"tx_hash": "0x1", "record_id": 1}
        result = self.service(chain, huggingface=FakeBackend(answer)).run(query, model_id=4)
        chain.get_inference.return_value = SimpleNamespace(
            record_id=1, input_hash=result.input_hash, output_hash=result.output_hash)
        chain.verify_inference.side_effect = lambda rid, i, o: (
            (i, o) == (result.input_hash, result.output_hash))
        return chain, result

    def test_the_original_texts_verify(self):
        chain, _ = self.anchored()
        self.assertTrue(self.service(chain).verify(1, "q", "a"))

    def test_a_changed_answer_fails(self):
        chain, _ = self.anchored()
        check = self.service(chain).check(1, "q", "b")
        self.assertFalse(check.passed)

    def test_disclosed_salts_verify_without_the_store(self):
        chain, result = self.anchored()
        for path in self.salts.glob("salt_*.json"):
            path.unlink()
        salts = RecordSalts.from_hex(result.input_salt, result.output_salt)
        self.assertTrue(self.service(chain).verify(1, "q", "a", salts))

    def test_without_salts_the_record_cannot_be_checked(self):
        chain, _ = self.anchored()
        for path in self.salts.glob("salt_*.json"):
            path.unlink()
        with self.assertRaises(SaltNotFound):
            self.service(chain).verify(1, "q", "a")
        chain.verify_inference.assert_not_called()


if __name__ == "__main__":
    unittest.main()
