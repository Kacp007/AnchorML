"""
TrainingService -- single orchestration entry point for training + provenance
+ on-chain registration. Both the CLI and the Streamlit UI go through here so
the full flow stays identical and DRY.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from anchor_ml.core.config import Config
from anchor_ml.provenance import build_model_provenance, provenance_hash, write_manifest
from anchor_ml.provenance.manifest import manifest_uri
from anchor_ml.training.base import TrainingResult
from anchor_ml.training.telemetry import (
    update_registration_telemetry,
    write_training_telemetry,
)
from anchor_ml.training.params_store import attach_registration, write_params_snapshot
from anchor_ml.training.registry import get_trainer

logger = logging.getLogger(__name__)


@dataclass
class RegistrationResult:
    model_id: Optional[int] = None
    tx_hash: Optional[str] = None
    provenance_hash: str = ""
    metadata_uri: str = ""
    manifest_path: str = ""
    gas: Optional[Dict[str, Any]] = None


@dataclass
class TrainAndRegisterResult:
    training: TrainingResult
    registration: Optional[RegistrationResult] = None


class TrainingService:
    """Run a training adapter, build provenance, and register on-chain."""

    def __init__(self, blockchain_service=None, models_dir: Optional[str] = None):
        self._bc = blockchain_service
        self._models_dir = models_dir or Config.MODELS_DIR

    def train(self, backend: str, **train_kwargs) -> TrainingResult:
        trainer = get_trainer(backend, models_dir=self._models_dir)
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        result = trainer.train(**train_kwargs)
        result.training_total_ms = (time.perf_counter() - started) * 1000
        result.training_started_at = started_at
        result.training_completed_at = datetime.now(timezone.utc).isoformat()
        try:
            write_training_telemetry(
                model_hash=result.model_hash,
                model_name=result.model_name,
                model_version=result.model_version,
                training_total_ms=result.training_total_ms,
                started_at=result.training_started_at,
                completed_at=result.training_completed_at,
            )
        except Exception:
            logger.exception("Failed to persist training benchmark telemetry")
        try:
            write_params_snapshot(result)
        except Exception:
            logger.exception("Failed to persist training parameter snapshot")
        return result

    def register(
        self,
        result: TrainingResult,
        description: str = "",
    ) -> RegistrationResult:
        """Build the provenance manifest and register the model on-chain."""
        prov = build_model_provenance(result)
        prov_hash = provenance_hash(prov)

        # Manifest filename keyed by model name+version until we know the id.
        ref = f"{result.model_name}_v{result.model_version}"
        manifest_path = write_manifest(prov, ref)
        # metadataURI points at the manifest that provenanceHash commits to.
        # Where the artifact itself lives is recorded inside that manifest, so
        # one on-chain pointer reaches both.
        metadata_uri = manifest_uri(manifest_path)

        try:
            attach_registration(
                result.model_hash,
                provenance_hash=prov_hash,
                metadata_uri=metadata_uri,
            )
        except Exception:
            logger.exception("Failed to link the training parameter snapshot")

        if not self._bc:
            return RegistrationResult(
                provenance_hash=prov_hash,
                metadata_uri=metadata_uri,
                manifest_path=str(manifest_path),
            )

        import json

        res = self._bc.register_model(
            model_name=result.model_name,
            model_version=result.model_version,
            model_hash=result.model_hash,
            dataset_hash=result.dataset_hash,
            training_params=json.dumps(result.training_params),
            accuracy=int(result.accuracy * 10000),
            model_type=result.model_type,
            description=description or f"{result.task_type} ({result.framework})",
            provenance_hash=prov_hash,
            metadata_uri=metadata_uri,
        )

        receipt = res.get("receipt")
        gas = receipt.as_dict() if receipt is not None else None
        try:
            update_registration_telemetry(
                result.model_hash,
                model_id=res.get("model_id"),
                tx_hash=res.get("tx_hash"),
                receipt=gas,
            )
        except Exception:
            logger.exception("Failed to persist registration benchmark telemetry")
        try:
            attach_registration(result.model_hash, model_id=res.get("model_id"))
        except Exception:
            logger.exception("Failed to link the training parameter snapshot")
        return RegistrationResult(
            model_id=res.get("model_id"),
            tx_hash=res.get("tx_hash"),
            provenance_hash=prov_hash,
            metadata_uri=metadata_uri,
            manifest_path=str(manifest_path),
            gas=gas,
        )

    def train_and_register(
        self,
        backend: str,
        register: bool = True,
        description: str = "",
        **train_kwargs,
    ) -> TrainAndRegisterResult:
        result = self.train(backend, **train_kwargs)
        registration = self.register(result, description=description) if register else None
        return TrainAndRegisterResult(training=result, registration=registration)
