"""On-chain records as read from the contracts (models, audits, inference
records, batch roots) and decoded contract events.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class ChainEvents:
    """Decoded contract events, plus the block ranges that could not be read."""

    by_block: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    failed_ranges: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class ModelRecord:
    model_id: int
    model_name: str
    model_version: str
    model_hash: str
    dataset_hash: str
    training_params: str
    accuracy: int
    ipfs_cid: str
    owner: str
    timestamp: int
    model_type: str
    description: str
    is_active: bool
    provenance_hash: str = ""
    metadata_uri: str = ""


@dataclass
class AuditRecord:
    audit_id: int
    model_id: int
    auditor: str
    timestamp: int
    audit_type: str
    result: str
    score: int
    report_hash: str
    is_passed: bool


@dataclass
class InferenceRecord:
    record_id: int
    user: str
    input_hash: str
    output_hash: str
    timestamp: int
    model_id: int


@dataclass
class BatchRecord:
    """A batch root anchored in ``InferenceStore`` (see ``anchor_ml/anchoring/merkle.py``)."""

    batch_id: int
    submitter: str
    timestamp: int
    model_id: int
    root: str
    count: int
