import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import Config
from provenance.manifest import (
    build_model_provenance,
    manifest_matches_hash,
    provenance_hash,
    read_manifest,
    write_manifest,
)
from training.base import TrainingResult


def _result(artifact_uri: str) -> TrainingResult:
    return TrainingResult(
        model_path="models/sentiment_v1.0.0.joblib",
        model_hash="a" * 64,
        dataset_hash="b" * 64,
        training_params={"C": 1.0},
        training_params_hash="c" * 64,
        accuracy=0.9,
        f1=0.88,
        model_name="sentiment",
        model_version="1.0.0",
        model_type="sklearn/LogisticRegression",
        artifact_uri=artifact_uri,
    )


class ManifestPointerTests(unittest.TestCase):
    """``metadataURI`` must lead to the manifest that ``provenanceHash``
    commits to, and the manifest must lead on to the artifact."""

    def test_written_manifest_is_readable_through_its_own_uri(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(Config, "MANIFESTS_DIR", directory):
                prov = build_model_provenance(_result("models/sentiment.joblib"))
                path = write_manifest(prov, "sentiment_v1.0.0")

                manifest = read_manifest(path.as_uri())
                self.assertIsNotNone(manifest)
                self.assertEqual(
                    manifest["artifact_uri"], "models/sentiment.joblib"
                )
                self.assertTrue(
                    manifest_matches_hash(manifest, provenance_hash(prov))
                )
                self.assertTrue(
                    manifest_matches_hash(manifest, "0x" + provenance_hash(prov))
                )

    def test_a_uri_that_is_not_a_manifest_reads_as_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "model.joblib"
            artifact.write_bytes(b"\x00binary-not-json")
            self.assertIsNone(read_manifest(artifact.as_uri()))
            self.assertIsNone(read_manifest(str(artifact)))
            self.assertIsNone(read_manifest(""))
            self.assertIsNone(read_manifest("https://huggingface.co/user/model"))

    def test_edited_manifest_no_longer_matches_the_anchored_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(Config, "MANIFESTS_DIR", directory):
                prov = build_model_provenance(_result("models/sentiment.joblib"))
                anchored = provenance_hash(prov)
                path = write_manifest(prov, "sentiment_v1.0.0")

                tampered = json.loads(path.read_text(encoding="utf-8"))
                tampered["metrics"]["accuracy"] = 0.99
                self.assertFalse(manifest_matches_hash(tampered, anchored))


if __name__ == "__main__":
    unittest.main()
