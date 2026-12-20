import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import Config
from core.context import resolve_context
from provenance.manifest import (
    build_model_provenance,
    manifest_matches_hash,
    manifest_uri,
    provenance_hash,
    read_manifest,
    write_manifest,
)
from training.base import TrainingResult


def isolated_context(directory, network="localhost"):
    """A context whose local state lives under *directory* (never the real .env)."""
    return resolve_context(network, environ={}, root=Path(directory))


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
            with Config.using(isolated_context(directory)):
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
            with Config.using(isolated_context(directory)):
                prov = build_model_provenance(_result("models/sentiment.joblib"))
                anchored = provenance_hash(prov)
                path = write_manifest(prov, "sentiment_v1.0.0")

                tampered = json.loads(path.read_text(encoding="utf-8"))
                tampered["metrics"]["accuracy"] = 0.99
                self.assertFalse(manifest_matches_hash(tampered, anchored))


class PerNetworkManifestTests(unittest.TestCase):
    def test_public_network_uri_carries_no_local_path(self):
        with tempfile.TemporaryDirectory() as directory:
            with Config.using(isolated_context(directory, "baseSepolia")):
                prov = build_model_provenance(_result("models/sentiment.joblib"))
                path = write_manifest(prov, "sentiment_v1.0.0")
                uri = manifest_uri(path)
                self.assertEqual(uri, "manifest://baseSepolia/model_sentiment_v1.0.0.json")
                self.assertNotIn(directory, uri)
                manifest = read_manifest(uri)
                self.assertTrue(manifest_matches_hash(manifest, provenance_hash(prov)))

    def test_local_network_keeps_an_absolute_file_uri(self):
        with tempfile.TemporaryDirectory() as directory:
            with Config.using(isolated_context(directory, "localhost")):
                path = write_manifest(build_model_provenance(_result("m")), "s_v1")
                self.assertTrue(manifest_uri(path).startswith("file://"))
                self.assertEqual(path.parent.name, "localhost")

    def test_the_same_model_on_two_networks_keeps_two_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for network, accuracy in (("localhost", 0.8), ("baseSepolia", 0.9)):
                with Config.using(isolated_context(directory, network)):
                    result = _result("m")
                    result.accuracy, result.metrics = accuracy, {"accuracy": accuracy}
                    paths[network] = write_manifest(build_model_provenance(result), "s_v1")
            self.assertNotEqual(paths["localhost"], paths["baseSepolia"])
            local = json.loads(paths["localhost"].read_text(encoding="utf-8"))
            self.assertEqual(local["metrics"]["accuracy"], 0.8)

    def test_pointer_cannot_escape_the_manifest_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            with Config.using(isolated_context(directory, "baseSepolia")):
                self.assertIsNone(read_manifest("manifest://../secret.json"))
                self.assertIsNone(read_manifest("manifest://baseSepolia/../x.json"))


if __name__ == "__main__":
    unittest.main()
