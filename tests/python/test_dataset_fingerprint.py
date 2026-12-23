import hashlib
import json
import tempfile
import unittest
from unittest import mock

from anchor_ml.core.hashing import sha256_json_lines
from anchor_ml.training.data import dataset_fingerprint

SOURCE = {"name": "demo", "seed": 42}


def fingerprint(train, test=None):
    splits = {"train": train} if test is None else {"train": train, "test": test}
    return dataset_fingerprint(splits, SOURCE)[0]


class JsonLinesTests(unittest.TestCase):
    def test_a_newline_inside_a_text_is_not_a_row_boundary(self):
        self.assertNotEqual(sha256_json_lines([["a\nb"]]), sha256_json_lines([["a"], ["b"]]))

    def test_rows_are_canonical_json_lines(self):
        expected = hashlib.sha256('["zażółć",1]\n["b",0]\n'.encode("utf-8")).hexdigest()
        self.assertEqual(sha256_json_lines([["zażółć", 1], ["b", 0]]), expected)


class DatasetFingerprintTests(unittest.TestCase):
    train = [["good film", 1], ["bad film", 0]]
    test = [["fine film", 1]]

    def test_labels_are_covered(self):
        relabelled = [["good film", 0], ["bad film", 0]]
        self.assertNotEqual(fingerprint(self.train, self.test), fingerprint(relabelled, self.test))

    def test_the_split_boundary_is_covered(self):
        moved_train, moved_test = self.train[:1], self.train[1:] + self.test
        self.assertNotEqual(fingerprint(self.train, self.test), fingerprint(moved_train, moved_test))

    def test_the_test_split_is_covered(self):
        self.assertNotEqual(fingerprint(self.train, self.test),
                            fingerprint(self.train, [["fine film", 0]]))

    def test_row_order_is_covered(self):
        self.assertNotEqual(fingerprint(self.train), fingerprint(self.train[::-1]))

    def test_the_source_is_covered(self):
        a = dataset_fingerprint({"train": self.train}, {"name": "demo", "seed": 42})[0]
        b = dataset_fingerprint({"train": self.train}, {"name": "demo", "seed": 7})[0]
        self.assertNotEqual(a, b)

    def test_rows_may_be_any_iterable_of_sequences(self):
        lazy = zip(("good film", "bad film"), (1, 0))
        self.assertEqual(fingerprint(lazy, iter([("fine film", 1)])), fingerprint(self.train, self.test))

    def test_pinned_vector(self):
        digest, descriptor = dataset_fingerprint(
            {"train": [["x", 0]], "test": [["y", 1]]}, {"name": "d"})

        def line(row):
            return hashlib.sha256((json.dumps(row, separators=(",", ":")) + "\n").encode()).hexdigest()

        self.assertEqual(descriptor, {
            "source": {"name": "d"},
            "splits": {"train": {"rows": 1, "hash": line(["x", 0])},
                       "test": {"rows": 1, "hash": line(["y", 1])}},
        })
        self.assertEqual(digest, "d054c307eaa3a61159f2cd0d57e33aa7555f2bc7763f6cf9532fe6dc7091225e")


class FakeDataset:
    def __init__(self, columns):
        self._columns = columns
        self.column_names = list(columns)

    def __getitem__(self, name):
        return list(self._columns[name])


class SklearnAdapterTests(unittest.TestCase):
    def test_the_adapter_fingerprints_both_splits_with_labels(self):
        from anchor_ml.training.adapters.sklearn_text import SklearnTextClassifier

        texts = [f"{'good' if i % 2 else 'bad'} film number {i}" for i in range(10)]
        labels = [i % 2 for i in range(10)]
        ds = FakeDataset({"text": texts, "label": labels})
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("anchor_ml.training.adapters.sklearn_text.load_hf_dataset",
                           return_value=ds):
            result = SklearnTextClassifier(models_dir=tmp).train(
                dataset_name="demo", max_samples=10, model_name="m")
        splits = result.dataset["splits"]
        self.assertEqual((splits["train"]["rows"], splits["test"]["rows"]), (8, 2))
        self.assertEqual(splits["train"]["hash"],
                         sha256_json_lines([t, label] for t, label in zip(texts[:8], labels[:8])))
        self.assertEqual(splits["test"]["hash"],
                         sha256_json_lines([t, label] for t, label in zip(texts[8:], labels[8:])))
        self.assertEqual(result.dataset["source"]["train_ratio"], 0.8)
        self.assertEqual(result.dataset_hash, dataset_fingerprint(
            {"train": zip(texts[:8], labels[:8]), "test": zip(texts[8:], labels[8:])},
            result.dataset["source"])[0])


if __name__ == "__main__":
    unittest.main()
