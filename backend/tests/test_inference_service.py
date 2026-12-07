import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.hashing import sha256_text
from inference import InferenceService


class FakeBackend:
    def __init__(self, answer="positive"):
        self.answer = answer
        self.calls = []

    def infer(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return self.answer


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


class RunTests(unittest.TestCase):
    def test_run_hashes_both_texts_and_stores_the_record(self):
        chain = mock.Mock()
        chain.store_inference.return_value = {"tx_hash": "0xabc", "record_id": 12}
        result = service(chain, huggingface=FakeBackend("yes")).run("query?", model_id=5)
        self.assertEqual((result.question, result.answer), ("query?", "yes"))
        self.assertEqual(result.input_hash, sha256_text("query?"))
        self.assertEqual(result.output_hash, sha256_text("yes"))
        self.assertEqual((result.tx_hash, result.record_id), ("0xabc", 12))
        chain.store_inference.assert_called_once_with(5, sha256_text("query?"), sha256_text("yes"))

    def test_run_without_storing(self):
        chain = mock.Mock()
        result = service(chain, huggingface=FakeBackend()).run("q", store_on_chain=False)
        chain.store_inference.assert_not_called()
        self.assertIsNone(result.tx_hash)
        self.assertIsNone(result.record_id)
        self.assertEqual(result.output_hash, sha256_text("positive"))

    def test_run_passes_the_backend_options_through(self):
        fake = FakeBackend()
        service(None, openai=fake).run("q", backend="openai", openai_model="gpt-x")
        self.assertEqual(fake.calls[0][1]["openai_model"], "gpt-x")


if __name__ == "__main__":
    unittest.main()
