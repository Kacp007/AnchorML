import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import Config
from core.context import resolve_context
from training.base import TrainingResult
from training.params_store import (
    attach_registration,
    diff_params,
    parse_onchain_params,
    read_params_snapshot,
    write_params_snapshot,
)

MODEL_HASH = "a" * 64
PROVENANCE_HASH = "d" * 64


def isolated_context(directory, network="localhost"):
    """A context whose local state lives under *directory* (never the real .env)."""
    return resolve_context(network, environ={}, root=Path(directory))


def _result(**overrides) -> TrainingResult:
    defaults = dict(
        model_path="models/sentiment_v1.0.0.joblib",
        model_hash=MODEL_HASH,
        dataset_hash="b" * 64,
        training_params={"dataset": "imdb", "C": 1.0, "max_features": 5000},
        training_params_hash="c" * 64,
        accuracy=0.9,
        f1=0.88,
        model_name="sentiment",
        model_version="1.0.0",
        model_type="sklearn/LogisticRegression",
    )
    defaults.update(overrides)
    return TrainingResult(**defaults)


class ParamsSnapshotTests(unittest.TestCase):
    def test_snapshot_is_readable_by_every_recorded_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            with Config.using(isolated_context(directory)):
                write_params_snapshot(_result())
                attach_registration(
                    MODEL_HASH, model_id=4, provenance_hash=PROVENANCE_HASH
                )

                by_model = read_params_snapshot(f"0x{MODEL_HASH.upper()}")
                self.assertEqual(by_model["training_params"]["C"], 1.0)
                self.assertEqual(by_model["registration"]["model_id"], 4)

                by_provenance = read_params_snapshot(PROVENANCE_HASH)
                self.assertEqual(by_provenance["model_hash"], MODEL_HASH)

                self.assertIsNone(read_params_snapshot("e" * 64))

    def test_retraining_writes_a_separate_snapshot(self):
        other_hash = "f" * 64
        with tempfile.TemporaryDirectory() as directory:
            with Config.using(isolated_context(directory)):
                write_params_snapshot(_result())
                write_params_snapshot(
                    _result(
                        model_hash=other_hash,
                        training_params={
                            "dataset": "imdb", "C": 5.0, "max_features": 5000,
                        },
                    )
                )

                registered = read_params_snapshot(MODEL_HASH)["training_params"]
                on_disk = read_params_snapshot(other_hash)["training_params"]
                changed = [
                    row for row in diff_params(registered, on_disk)
                    if not row.matches
                ]
                self.assertEqual([row.name for row in changed], ["C"])
                self.assertEqual((changed[0].left, changed[0].right), (1.0, 5.0))


class ParamDiffTests(unittest.TestCase):
    def test_json_round_tripped_numbers_are_not_reported_as_changes(self):
        rows = {row.name: row for row in diff_params({"epochs": 2}, {"epochs": 2.0})}
        self.assertTrue(rows["epochs"].matches)

    def test_missing_keys_are_attributed_to_a_side(self):
        rows = {row.name: row for row in diff_params({"a": 1}, {"b": 2})}
        self.assertEqual(rows["a"].status, "only-left")
        self.assertEqual(rows["b"].status, "only-right")

    def test_on_chain_params_survive_a_malformed_string(self):
        self.assertEqual(parse_onchain_params('{"epochs": 3}'), {"epochs": 3})
        self.assertIsNone(parse_onchain_params("not json"))
        self.assertIsNone(parse_onchain_params(""))


class PerNetworkSnapshotTests(unittest.TestCase):
    def test_networks_do_not_see_each_others_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            with Config.using(isolated_context(directory, "baseSepolia")):
                write_params_snapshot(_result())
                self.assertIsNotNone(read_params_snapshot(MODEL_HASH))
            with Config.using(isolated_context(directory, "localhost")):
                self.assertIsNone(read_params_snapshot(MODEL_HASH))

    def test_localhost_still_reads_snapshots_written_before_namespacing(self):
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory) / "training-params"
            legacy.mkdir()
            (legacy / f"params_{MODEL_HASH}.json").write_text(
                '{"model_hash": "%s", "training_params": {"C": 2.0}}' % MODEL_HASH,
                encoding="utf-8")
            with Config.using(isolated_context(directory, "localhost")):
                self.assertEqual(read_params_snapshot(MODEL_HASH)["training_params"]["C"], 2.0)
            with Config.using(isolated_context(directory, "baseSepolia")):
                self.assertIsNone(read_params_snapshot(MODEL_HASH))


if __name__ == "__main__":
    unittest.main()
