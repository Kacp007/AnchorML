"""Durable snapshots of the hyper-parameters a model was actually trained with."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from anchor_ml.core.config import Config
from anchor_ml.core.hashing import normalize_hash

if TYPE_CHECKING:  # keep provenance/CLI imports out of the runtime path
    from anchor_ml.training.base import TrainingResult

SNAPSHOT_SCHEMA_VERSION = "1"

_MISSING = object()


@dataclass(frozen=True)
class ParamDiffRow:
    """One parameter compared between two sources."""

    name: str
    left: Any
    right: Any
    status: str  # "match" | "changed" | "only-left" | "only-right"

    @property
    def matches(self) -> bool:
        return self.status == "match"


def _snapshot_name(model_hash: str) -> str:
    digest = normalize_hash(model_hash)
    if not digest or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("model_hash must be a hexadecimal value")
    return f"params_{digest}.json"


def _snapshot_path(model_hash: str) -> Path:
    """Where the active network's snapshot for *model_hash* is written."""
    return Config.CONTEXT.state.training_params.path(_snapshot_name(model_hash))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_params_snapshot(result: "TrainingResult") -> Path:
    """Persist the parameters and identity of a completed training run."""
    path = _snapshot_path(result.model_hash)
    existing = read_params_snapshot(result.model_hash) or {}
    payload = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "model_hash": normalize_hash(result.model_hash),
        "dataset_hash": normalize_hash(result.dataset_hash),
        "training_params_hash": normalize_hash(result.training_params_hash),
        "model_name": result.model_name,
        "model_version": result.model_version,
        "trainer": {
            "task_type": result.task_type,
            "framework": result.framework,
            "base_model": result.base_model,
            "model_type": result.model_type,
        },
        "training_params": dict(result.training_params or {}),
        "metrics": dict(result.metrics or {}),
        "artifact_uri": result.artifact_uri or result.model_path,
        "model_path": result.model_path,
        "trained_at": result.training_completed_at or _utc_now(),
        "registration": existing.get("registration"),
        "updated_at": _utc_now(),
    }
    _write_json_atomic(path, payload)
    return path


def attach_registration(
    model_hash: str,
    *,
    model_id: Optional[int] = None,
    provenance_hash: str = "",
    metadata_uri: str = "",
) -> Optional[Path]:
    """Record the on-chain identity so a snapshot is findable by any hash."""
    payload = read_params_snapshot(model_hash)
    if payload is None:
        return None
    registration = dict(payload.get("registration") or {})
    if model_id is not None:
        registration["model_id"] = int(model_id)
    if provenance_hash:
        registration["provenance_hash"] = normalize_hash(provenance_hash)
    if metadata_uri:
        registration["metadata_uri"] = metadata_uri
    payload["registration"] = registration
    payload["updated_at"] = _utc_now()
    path = _snapshot_path(model_hash)
    _write_json_atomic(path, payload)
    return path


def read_params_snapshot(query_hash: str) -> Optional[Dict[str, Any]]:
    """Look a snapshot up by model, provenance, dataset or parameter hash."""
    target = normalize_hash(query_hash)
    if not target:
        return None

    try:
        direct = Config.CONTEXT.state.training_params.find(_snapshot_name(target))
    except ValueError:
        return None
    payload = _load(direct) if direct is not None else None
    if payload is not None:
        return payload

    for candidate in _iter_snapshots():
        registration = candidate.get("registration") or {}
        known = {
            normalize_hash(candidate.get("model_hash", "")),
            normalize_hash(candidate.get("dataset_hash", "")),
            normalize_hash(candidate.get("training_params_hash", "")),
            normalize_hash(registration.get("provenance_hash", "")),
        }
        if target in known - {""}:
            return candidate
    return None


def _iter_snapshots():
    for path in Config.CONTEXT.state.training_params.glob("params_*.json"):
        payload = _load(path)
        if payload is not None:
            yield payload


def _load(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def diff_params(left: Optional[dict], right: Optional[dict]) -> List[ParamDiffRow]:
    """Compare two parameter dictionaries key by key.

    Values are compared after normalising numeric types so that ``2`` and
    ``2.0`` -- which JSON round-trips can introduce -- are not reported as a
    difference.
    """
    left = dict(left or {})
    right = dict(right or {})
    rows: List[ParamDiffRow] = []
    for name in sorted(set(left) | set(right)):
        lval = left.get(name, _MISSING)
        rval = right.get(name, _MISSING)
        if lval is _MISSING:
            rows.append(ParamDiffRow(name, None, rval, "only-right"))
        elif rval is _MISSING:
            rows.append(ParamDiffRow(name, lval, None, "only-left"))
        elif _equivalent(lval, rval):
            rows.append(ParamDiffRow(name, lval, rval, "match"))
        else:
            rows.append(ParamDiffRow(name, lval, rval, "changed"))
    return rows


def _equivalent(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return float(left) == float(right)
    return left == right


def parse_onchain_params(training_params: str) -> Optional[Dict[str, Any]]:
    """Decode the JSON parameter string stored in the model registry."""
    if not training_params:
        return None
    try:
        value = json.loads(training_params)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None
