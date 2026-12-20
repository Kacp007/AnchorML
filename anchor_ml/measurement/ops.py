"""
Measurement operations: one app action each, run through the app's own code.

Scenarios compose these. An operation never reimplements the action:

* chain writes build the app's ``ContractCall`` (``BlockchainService.<op>_call``)
  and go through the run's :class:`~anchor_ml.measurement.probe.TxProbe`,
  which signs and sends them with the service's own path and measures them
  (one row schema, finality tracking);
* batches go through ``anchoring.batches.anchor_batch`` (tree, batch files,
  root transaction through the probe);
* proofs and their verification use ``anchoring.merkle`` and the contract view;
* inference uses ``InferenceService.infer`` and hashing ``core.hashing``.

Timed operations return the value and the time taken (``perf_counter``) of
the action alone.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from anchor_ml.anchoring import merkle
from anchor_ml.anchoring.batches import AnchoredBatch, BatchRecordRef, anchor_batch
from anchor_ml.core.hashing import canonical_json, sha256_json, sha256_text
from anchor_ml.measurement.probe import TxProbe
from anchor_ml.measurement.transactions import TxMeasurement


@dataclass(frozen=True)
class Timed:
    """A value and the milliseconds its operation took."""

    value: Any
    ms: float


def _ms_since(started: float) -> float:
    return (time.perf_counter() - started) * 1000


# ----------------------------------------------------------------------
# Chain writes
# ----------------------------------------------------------------------

def anchor_record(probe: TxProbe, model_id: int, input_hash: str, output_hash: str, *,
                  op: str = "storeRecord", iteration: int = 0,
                  warmup: bool = False) -> TxMeasurement:
    """Anchor one inference record (``storeRecord``)."""
    call = probe.bc.store_inference_call(model_id, input_hash, output_hash)
    return probe.measure(call, op=op, iteration=iteration, warmup=warmup)


def register_model(probe: TxProbe, *, op: str = "registerModel", iteration: int = 0,
                   warmup: bool = False, **fields) -> TxMeasurement:
    """Register a model (``registerModel``) with the given fields."""
    return probe.measure(probe.bc.register_model_call(**fields), op=op,
                         iteration=iteration, warmup=warmup)


def audit_payload(model_id: int, report: Dict[str, Any]) -> Dict[str, Any]:
    """``recordAudit`` fields of a passed audit, as the app's automatic audit
    writes them: the canonical report, score 100 and the report's hash."""
    return dict(model_id=model_id, audit_type="inference", result=canonical_json(report),
                score=100, report_hash=sha256_json(report), is_passed=True)


def record_audit(probe: TxProbe, model_id: int, report: Dict[str, Any], *,
                 op: str = "recordAudit", iteration: int = 0,
                 warmup: bool = False) -> TxMeasurement:
    """Create a ``ModelAudit`` record for *report*."""
    call = probe.bc.record_audit_call(**audit_payload(model_id, report))
    return probe.measure(call, op=op, iteration=iteration, warmup=warmup)


def anchor_records_batch(probe: TxProbe, model_id: int, records: Sequence[BatchRecordRef], *,
                         op: str = "storeBatchRoot", iteration: int = 0,
                         warmup: bool = False) -> AnchoredBatch:
    """Anchor *records* under one Merkle root through the app's batch path."""
    return anchor_batch(probe.bc, model_id, records,
                        sender=probe.sender(op=op, iteration=iteration, warmup=warmup))


# ----------------------------------------------------------------------
# Proofs
# ----------------------------------------------------------------------

def batch_proofs(tree: merkle.MerkleTree, count: int) -> Timed:
    """Every inclusion proof of a tree of *count* leaves (value: the proofs)."""
    started = time.perf_counter()
    proofs = [tree.proof(i) for i in range(count)]
    return Timed(proofs, _ms_since(started))


def verify_in_app(root: bytes, model_id: int, records: Sequence[BatchRecordRef],
                  proofs: Sequence[Sequence[bytes]]) -> Timed:
    """Verify every proof in the app as the contract does: hash the leaf from
    the record, fold the proof up to the root (value: one verdict per record)."""
    started = time.perf_counter()
    verdicts = [merkle.verify(root, merkle.leaf_hash(model_id, r.index, r.input_hash,
                                                     r.output_hash), proof)
                for r, proof in zip(records, proofs)]
    return Timed(verdicts, _ms_since(started))


def verify_on_chain(bc, batch_id: int, records: Sequence[BatchRecordRef],
                    hex_proofs: Dict[int, List[str]], indexes: Sequence[int]) -> Timed:
    """``verifyBatchRecord`` by ``eth_call`` for *indexes* (value: verdicts)."""
    started = time.perf_counter()
    verdicts = [bc.verify_batch_record(batch_id, i, records[i].input_hash,
                                       records[i].output_hash, hex_proofs[i])
                for i in indexes]
    return Timed(verdicts, _ms_since(started))


# ----------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------

def infer_local(inference, artifact: str, query: str) -> Timed:
    """One local inference on *artifact* (value: the answer)."""
    started = time.perf_counter()
    answer = inference.infer(query, backend="local", local_model_path=artifact)
    return Timed(answer, _ms_since(started))


def hash_record(query: str, answer: str) -> Timed:
    """The record's SHA-256 query and answer hashes (value: the pair)."""
    started = time.perf_counter()
    pair: Tuple[str, str] = (sha256_text(query), sha256_text(answer))
    return Timed(pair, _ms_since(started))
