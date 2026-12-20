import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from anchor_ml.core.config import Config
from anchor_ml.core.context import resolve_context
from anchor_ml.training.base import TrainingResult
from anchor_ml.training.telemetry import (
    read_training_telemetry,
    update_registration_telemetry,
    write_training_telemetry,
)
from anchor_ml.training.service import TrainingService


def isolated_context(directory, network="localhost"):
    """A context whose local state lives under *directory* (never the real .env)."""
    return resolve_context(network, environ={}, root=Path(directory))


MODEL_HASH = "a" * 64


class TrainingTelemetryTests(unittest.TestCase):
    def test_round_trip_and_registration_update(self):
        with tempfile.TemporaryDirectory() as directory:
            with Config.using(isolated_context(directory)):
                path = write_training_telemetry(
                    model_hash=MODEL_HASH,
                    model_name="sentiment",
                    model_version="1.0.0",
                    training_total_ms=1234.5678,
                    started_at="2026-01-01T00:00:00+00:00",
                    completed_at="2026-01-01T00:00:01+00:00",
                )
                self.assertTrue(path.exists())
                self.assertEqual(
                    read_training_telemetry(MODEL_HASH)["training"]["total_ms"],
                    1234.568,
                )

                update_registration_telemetry(
                    MODEL_HASH,
                    model_id=7,
                    tx_hash="0xtx",
                    receipt={
                        "gas_used": 250000,
                        "effective_gas_price": 10,
                        "tx_cost_wei": 2500000,
                        "tx_cost_gwei": 0.0025,
                        "tx_cost_eth": 0.0000000000025,
                        "sign_ms": 2.0,
                        "submit_ms": 3.0,
                        "mined_ms": 5.0,
                        "total_ms": 10.0,
                    },
                )

                telemetry = read_training_telemetry(MODEL_HASH)
                self.assertEqual(telemetry["registration"]["model_id"], 7)
                self.assertEqual(telemetry["registration"]["gas_used"], 250000)
                self.assertEqual(telemetry["registration"]["total_ms"], 10.0)

    def test_training_service_measures_and_persists_duration(self):
        result = TrainingResult(
            model_path="model",
            model_hash=MODEL_HASH,
            dataset_hash="b" * 64,
            training_params={},
            training_params_hash="c" * 64,
            accuracy=0.9,
            f1=0.8,
            model_name="sentiment",
            model_version="1.0.0",
            model_type="classification",
        )

        class FakeTrainer:
            def train(self, **_kwargs):
                return result

        with (
            patch("anchor_ml.training.service.get_trainer", return_value=FakeTrainer()),
            patch("anchor_ml.training.service.write_training_telemetry") as write,
            patch("anchor_ml.training.service.write_params_snapshot"),
        ):
            measured = TrainingService().train("fake")

        self.assertGreaterEqual(measured.training_total_ms, 0)
        self.assertTrue(measured.training_started_at)
        self.assertTrue(measured.training_completed_at)
        write.assert_called_once()
        self.assertEqual(write.call_args.kwargs["model_hash"], MODEL_HASH)

    def test_server_registration_persists_receipt_metrics(self):
        result = TrainingResult(
            model_path="model",
            model_hash=MODEL_HASH,
            dataset_hash="b" * 64,
            training_params={},
            training_params_hash="c" * 64,
            accuracy=0.9,
            f1=0.8,
            model_name="sentiment",
            model_version="1.0.0",
            model_type="classification",
        )

        class FakeReceipt:
            def as_dict(self):
                return {"gas_used": 123, "total_ms": 4.5}

        class FakeBlockchain:
            def register_model(self, **_kwargs):
                return {
                    "model_id": 9,
                    "tx_hash": "0xtx",
                    "receipt": FakeReceipt(),
                }

        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "manifest.json"
            with (
                patch("anchor_ml.training.service.build_model_provenance", return_value=object()),
                patch("anchor_ml.training.service.provenance_hash", return_value="d" * 64),
                patch("anchor_ml.training.service.write_manifest", return_value=manifest_path),
                patch("anchor_ml.training.service.update_registration_telemetry") as update,
                patch("anchor_ml.training.service.attach_registration"),
            ):
                registration = TrainingService(
                    blockchain_service=FakeBlockchain()
                ).register(result)

        self.assertEqual(registration.model_id, 9)
        self.assertEqual(registration.gas["gas_used"], 123)
        update.assert_called_once_with(
            MODEL_HASH,
            model_id=9,
            tx_hash="0xtx",
            receipt={"gas_used": 123, "total_ms": 4.5},
        )


class GeneralBenchmarkPersistTests(unittest.TestCase):
    def test_latest_suite_round_trips(self):
        from anchor_ml.benchmark import (
            read_latest_general_benchmark,
            write_general_benchmark_results,
        )

        payload = {"register": {"avg_gas": 210000, "avg_ms": 12.5}}
        with tempfile.TemporaryDirectory() as directory:
            with Config.using(isolated_context(directory)):
                path = write_general_benchmark_results(payload)
                self.assertTrue(path.exists())
                saved = read_latest_general_benchmark()
        self.assertEqual(saved["results"]["register"]["avg_gas"], 210000)
        self.assertIn("saved_at", saved)
        self.assertIn("hardware", saved)


if __name__ == "__main__":
    unittest.main()
