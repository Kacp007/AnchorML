import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from anchor_ml.inference import InferenceService, model_cache
from anchor_ml.inference.sklearn_backend import SklearnBackend


class ModelCacheTests(unittest.TestCase):
    def setUp(self):
        model_cache.clear()
        self.addCleanup(model_cache.clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.loads = 0

    def load(self):
        self.loads += 1
        return f"model #{self.loads}"

    def touch(self, path: Path, content: bytes, mtime_ns: int):
        path.write_bytes(content)
        os.utime(path, ns=(mtime_ns, mtime_ns))

    def test_an_unchanged_artifact_is_loaded_once(self):
        f = self.root / "m.joblib"
        self.touch(f, b"v1", 1_000_000_000)
        self.assertEqual(model_cache.cached("s", [f], self.load), "model #1")
        self.assertEqual(model_cache.cached("s", [f], self.load), "model #1")
        self.assertEqual(self.loads, 1)

    def test_a_rewritten_file_is_loaded_again(self):
        f = self.root / "m.joblib"
        self.touch(f, b"v1", 1_000_000_000)
        model_cache.cached("s", [f], self.load)
        self.touch(f, b"v2", 2_000_000_000)
        self.assertEqual(model_cache.cached("s", [f], self.load), "model #2")

    def test_a_changed_file_inside_a_model_folder_is_noticed(self):
        folder = self.root / "clf"
        folder.mkdir()
        self.touch(folder / "config.json", b"{}", 1_000_000_000)
        model_cache.cached("s", [folder], self.load)
        self.touch(folder / "model.safetensors", b"weights", 1_000_000_000)
        model_cache.cached("s", [folder], self.load)
        self.assertEqual(self.loads, 2)

    def test_a_slot_holds_one_model(self):
        a, b = self.root / "a.joblib", self.root / "b.joblib"
        self.touch(a, b"a", 1_000_000_000)
        self.touch(b, b"b", 1_000_000_000)
        for path in (a, b, a):
            model_cache.cached("s", [path], self.load)
        self.assertEqual(self.loads, 3)

    def test_the_tag_tells_hub_models_apart(self):
        model_cache.cached("hub", [], self.load, tag="org/one")
        model_cache.cached("hub", [], self.load, tag="org/one")
        model_cache.cached("hub", [], self.load, tag="org/two")
        self.assertEqual(self.loads, 2)

    def test_clearing_forces_a_load(self):
        f = self.root / "m.joblib"
        self.touch(f, b"v1", 1_000_000_000)
        model_cache.cached("s", [f], self.load)
        InferenceService.clear_model_cache()
        model_cache.cached("s", [f], self.load)
        self.assertEqual(self.loads, 2)


class SklearnBackendCacheTests(unittest.TestCase):
    def setUp(self):
        model_cache.clear()
        self.addCleanup(model_cache.clear)

    def test_repeated_queries_load_the_model_once(self):
        pipe = mock.Mock()
        pipe.predict.return_value = [1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m_v1.0.0.joblib"
            path.write_bytes(b"x")
            path.with_suffix(".meta.json").write_text(
                '{"label_map": {"0": "neg", "1": "pos"}}', encoding="utf-8")
            with mock.patch("anchor_ml.inference.sklearn_backend.joblib.load",
                            return_value=pipe) as load:
                answers = [SklearnBackend().infer("q", model_path=str(path)) for _ in range(3)]
        self.assertEqual(answers, ["pos"] * 3)
        self.assertEqual(load.call_count, 1)
        self.assertEqual(pipe.predict.call_count, 3)


if __name__ == "__main__":
    unittest.main()
