"""
Build, hash, and persist provenance manifests.

The manifest is the off-chain source of truth; its canonical-JSON hash
(``provenanceHash``) and a pointer (``metadataURI``) are what we store on-chain.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional
from urllib.parse import unquote, urlparse

from core.config import Config
from core.hashing import canonical_json, normalize_hash, sha256_json
from provenance.schema import SCHEMA_VERSION, ModelProvenance, capture_environment

if TYPE_CHECKING:  # avoid importing training at module load (keeps layers clean)
    from training.base import TrainingResult

logger = logging.getLogger(__name__)


def _normalize_label_map(label_map):
    """Force string keys so the manifest hash round-trips through JSON.

    JSON object keys are always strings. If we hashed a dict with *int* keys the
    canonical sort would be numeric, but after reading the manifest back the keys
    are strings and sort lexicographically -- producing a different hash for the
    same (untampered) content once there are 10+ classes. Normalizing to string
    keys up front makes the write/read hashes identical.
    """
    if not label_map:
        return label_map
    return {str(k): v for k, v in label_map.items()}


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
        label_map=_normalize_label_map(result.label_map),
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


def _uri_to_path(metadata_uri: str) -> Optional[Path]:
    """Resolve a ``file://`` URI or plain path to a local filesystem Path."""
    uri = str(metadata_uri)
    if uri.startswith(("http://", "https://")):
        return None  # remote/Hub artifact, not a local manifest file
    if uri.startswith("file://"):
        p = unquote(urlparse(uri).path)
        # Windows file URIs look like file:///F:/...; strip the leading slash.
        if len(p) > 2 and p[0] == "/" and p[2] == ":":
            p = p[1:]
        return Path(p)
    return Path(uri)


def read_manifest(metadata_uri: str) -> Optional[dict]:
    """Load an off-chain provenance manifest from a metadata URI or path.

    Handles ``file://`` URIs and plain filesystem paths. Returns the parsed
    JSON dict, or ``None`` if it cannot be read (e.g. a remote Hub artifact URI
    or a missing file).
    """
    if not metadata_uri:
        return None
    path = _uri_to_path(metadata_uri)
    if path is None:
        return None
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        # Callers probe URIs that may legitimately point at something else
        # (an artifact registered before metadataURI meant "manifest"), so a
        # failure here is a normal negative answer, not a fault.
        logger.debug("No readable manifest at %s", path)
    return None


def manifest_matches_hash(manifest: dict, expected_hash: str) -> bool:
    """True if ``sha256_json(manifest)`` equals the on-chain provenance hash."""
    expected = normalize_hash(expected_hash)
    try:
        return bool(expected) and sha256_json(manifest) == expected
    except Exception:
        return False
