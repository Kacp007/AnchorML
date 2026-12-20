"""Durable performance telemetry for real training runs.

The provenance manifest is hashed before on-chain registration, so transaction
metrics cannot be added to it afterwards.  This sidecar keeps mutable benchmark
data separate from the integrity-protected provenance payload.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from anchor_ml.core.config import Config
from anchor_ml.core.hashing import normalize_hash

TELEMETRY_SCHEMA_VERSION = "1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _telemetry_name(model_hash: str) -> str:
    safe_hash = normalize_hash(model_hash)
    if not safe_hash or any(char not in "0123456789abcdef" for char in safe_hash):
        raise ValueError("model_hash must be a hexadecimal value")
    return f"training_{safe_hash}.json"


def _telemetry_path(model_hash: str) -> Path:
    """Where the active network's telemetry for *model_hash* is written."""
    return Config.CONTEXT.state.benchmark_results.path(_telemetry_name(model_hash))


def write_training_telemetry(
    *,
    model_hash: str,
    model_name: str,
    model_version: str,
    training_total_ms: float,
    started_at: str,
    completed_at: str,
) -> Path:
    """Create or replace telemetry captured for a completed training run."""
    path = _telemetry_path(model_hash)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_training_telemetry(model_hash) or {}
    payload = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "model_hash": model_hash,
        "model_name": model_name,
        "model_version": model_version,
        "training": {
            "total_ms": round(float(training_total_ms), 3),
            "started_at": started_at,
            "completed_at": completed_at,
        },
        "registration": existing.get("registration"),
        "updated_at": _utc_now(),
    }
    _write_json_atomic(path, payload)
    return path


def update_registration_telemetry(
    model_hash: str,
    *,
    model_id: Optional[int],
    tx_hash: Optional[str],
    receipt: Optional[Dict[str, Any]],
) -> Optional[Path]:
    """Attach real registration receipt metrics to existing training telemetry."""
    payload = read_training_telemetry(model_hash)
    if payload is None:
        return None

    gas = dict(receipt or {})
    payload["registration"] = {
        "model_id": model_id,
        "tx_hash": tx_hash or gas.get("tx_hash"),
        "block_number": gas.get("block_number"),
        "gas_used": gas.get("gas_used"),
        "effective_gas_price": gas.get("effective_gas_price"),
        "tx_cost_wei": gas.get("tx_cost_wei"),
        "tx_cost_gwei": gas.get("tx_cost_gwei"),
        "tx_cost_eth": gas.get("tx_cost_eth"),
        "sign_ms": float(gas.get("sign_ms") or 0),
        "submit_ms": float(gas.get("submit_ms") or 0),
        "mined_ms": float(gas.get("mined_ms") or 0),
        "total_ms": float(gas.get("total_ms") or 0),
    }
    payload["updated_at"] = _utc_now()
    path = _telemetry_path(model_hash)
    _write_json_atomic(path, payload)
    return path


def read_training_telemetry(model_hash: str) -> Optional[Dict[str, Any]]:
    """Read telemetry by model hash, returning ``None`` when unavailable."""
    try:
        path = Config.CONTEXT.state.benchmark_results.find(_telemetry_name(model_hash))
        if path is not None:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None
    return None


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)
