"""
Build, hash, and persist provenance manifests.

The manifest is the off-chain source of truth; its canonical-JSON hash
(``provenanceHash``) and a pointer (``metadataURI``) are what we store on-chain.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from core.config import Config
from core.hashing import canonical_json, sha256_json
from provenance.schema import SCHEMA_VERSION, ModelProvenance, capture_environment

if TYPE_CHECKING:  # avoid importing training at module load (keeps layers clean)
    from training.base import TrainingResult

logger = logging.getLogger(__name__)


def build_model_provenance(result: "TrainingResult") -> ModelProvenance:
    """Construct a ``ModelProvenance`` from a training result."""
    return ModelProvenance(
        schema_version=SCHEMA_VERSION,
        model_name=result.model_name,
        model_version=result.model_version,
        task_type=result.task_type,
        framework=result.framework,
        base_model=result.base_model,
        model_type=result.model_type,
        artifact_hash=result.model_hash,
        artifact_uri=result.artifact_uri or result.model_path,
        dataset_fingerprint=result.dataset_hash,
        training_params=result.training_params,
        training_params_hash=result.training_params_hash,
        metrics=result.metrics or {"accuracy": result.accuracy, "f1": result.f1},
        environment=capture_environment().to_dict(),
        label_map=result.label_map,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def provenance_hash(prov: ModelProvenance) -> str:
    """Canonical SHA-256 of the manifest payload (the on-chain anchor)."""
    return sha256_json(prov.to_dict())


def write_manifest(prov: ModelProvenance, model_ref: str) -> Path:
    """Persist the manifest to ``manifests/model_<ref>.json`` and return path."""
    manifests_dir = Path(Config.MANIFESTS_DIR)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    safe_ref = str(model_ref).replace("/", "_")
    path = manifests_dir / f"model_{safe_ref}.json"
    path.write_text(canonical_json(prov.to_dict()), encoding="utf-8")
    logger.info("Wrote provenance manifest to %s", path)
    return path
