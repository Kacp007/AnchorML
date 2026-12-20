"""CSV export of the training matrix (``scripts/run_training_matrix.py``).

One CSV per run and one cumulative CSV per network, named by the network
context's results policy. Only rows that trained in this run (status ``ok``)
are appended to the cumulative file: skipped rows carry no new measurement
and failed rows no data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from anchor_ml.core.context import NetworkContext, ResultsNaming
from anchor_ml.core.csvio import append_csv, write_csv
from anchor_ml.core.hashing import canonical_json

COLUMNS = [
    "run_id", "network", "chain_id", "id", "group", "backend", "max_samples",
    "model_name", "model_version", "params", "status", "model_id", "tx_hash",
    "gas_used", "tx_cost_eth", "training_total_ms", "registration_total_ms",
    "sign_ms", "submit_ms", "mined_ms", "model_hash", "dataset_hash",
    "provenance_hash", "finished_at",
]


def csv_row(run_id: str, ctx: NetworkContext, record: Dict[str, Any], finished_at: str) -> Dict[str, Any]:
    row = {col: record.get(col, "") for col in COLUMNS}
    row.update(
        run_id=run_id,
        network=ctx.network,
        chain_id=ctx.profile.chain_id,
        params=canonical_json(record.get("params") or {}),
        finished_at=finished_at,
    )
    return {k: ("" if v is None else v) for k, v in row.items()}


def write_run(results: ResultsNaming, run_id: str, rows: Sequence[Dict[str, Any]]) -> Path:
    """(Re)write this run's CSV; called after every row so a crash keeps data."""
    return write_csv(results.training_matrix_run(run_id), COLUMNS, rows)


def append_completed(results: ResultsNaming, rows: Sequence[Dict[str, Any]]) -> Optional[Path]:
    trained: List[Dict[str, Any]] = [r for r in rows if r.get("status") == "ok"]
    if not trained:
        return None
    return append_csv(results.training_matrix_cumulative(), COLUMNS, trained)
