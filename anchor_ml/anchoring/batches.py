"""
Batched anchoring: many inference records under one on-chain Merkle root.

A batch is a list of record references (position, query hash, answer hash)
for one model. :func:`anchor_batch` builds the batch's Merkle tree
(``merkle.py``), anchors the root with ``InferenceStore.storeBatchRoot`` and
keeps the leaves in a batch file. The chain stores only the root, so without
that file no record of the batch can be proven.

Batch files live in ``ctx.state.batches`` (``<base>/<network>/``) and hold
hashes only, never query or answer text. A batch passes through two names:

* ``pending_<root>.json``: written before signing and updated with the tx hash
  once the node accepts it. It stays behind when anything fails, so an
  interrupted anchor can always be traced to its transaction (or to none).
* ``batch_<id>.json``: written atomically after a successful receipt; the
  pending file is then removed.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

from anchor_ml.anchoring import merkle
from anchor_ml.chain import (
    BlockchainService,
    ContractCall,
    TxReceiptInfo,
    receipt_succeeded,
)
from anchor_ml.core.context import NetworkContext
from anchor_ml.core.hashing import normalize_hash
from anchor_ml.anchoring.merkle import MerkleTree, leaf_hash, to_bytes32, to_hex

FILE_FORMAT = "anchor-ml-batch-v1"
STATUS_PENDING = "pending"
STATUS_REVERTED = "reverted"
STATUS_ANCHORED = "anchored"


# ----------------------------------------------------------------------
# Records and trees
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class BatchRecordRef:
    """One inference record in a batch: its position and its two hashes."""

    index: int
    input_hash: str
    output_hash: str


def index_records(pairs: Iterable[Tuple[str, str]]) -> List[BatchRecordRef]:
    """Number ``(input_hash, output_hash)`` pairs 0, 1, 2, ... in order."""
    return [BatchRecordRef(i, input_hash, output_hash)
            for i, (input_hash, output_hash) in enumerate(pairs)]


def _checked_records(records: Sequence[BatchRecordRef]) -> List[BatchRecordRef]:
    """Records sorted by index, with indexes exactly 0..k-1 and hashes normalized."""
    ordered = sorted(records, key=lambda r: int(r.index))
    if not ordered:
        raise ValueError("A batch needs at least one record")
    if [int(r.index) for r in ordered] != list(range(len(ordered))):
        raise ValueError("Batch record indexes must be exactly 0..k-1")
    return [BatchRecordRef(int(r.index), to_hex(to_bytes32(r.input_hash)),
                           to_hex(to_bytes32(r.output_hash))) for r in ordered]


def build_batch_tree(model_id: int, records: Sequence[BatchRecordRef]) -> MerkleTree:
    """The Merkle tree of a batch; leaf i is the record with index i."""
    return MerkleTree.build([
        leaf_hash(model_id, r.index, r.input_hash, r.output_hash) for r in records])


# ----------------------------------------------------------------------
# Anchoring
# ----------------------------------------------------------------------

@dataclass
class SentTransaction:
    """What a sender reports: the receipt, plus whatever it measured."""

    tx_hash: str
    receipt: Any
    measurement: Any = None


# A sender signs and sends one call and waits for its receipt. It must call
# on_submitted(tx_hash) once the node has accepted the transaction, at the
# latest before it returns (a measuring sender may wait until its timed
# section is over).
Sender = Callable[[ContractCall, Callable[[str], None]], SentTransaction]


def service_sender(bc: BlockchainService) -> Sender:
    """The default sender: the service's own sign, submit and receipt wait."""

    def send(call: ContractCall, on_submitted: Callable[[str], None]) -> SentTransaction:
        sent = bc.sign_and_submit(call)
        on_submitted(sent.tx_hash)
        receipt, mined_perf = bc.wait_for_receipt(sent.tx_hash)
        info = TxReceiptInfo.from_receipt(
            receipt,
            sent.tx_hash,
            sign_ms=sent.sign_ms,
            submit_ms=sent.submit_ms,
            mined_ms=(mined_perf - sent.submitted_perf) * 1000,
            total_ms=(mined_perf - sent.started_perf) * 1000,
        )
        return SentTransaction(sent.tx_hash, receipt, info)

    return send


@dataclass
class AnchoredBatch:
    batch_id: int
    model_id: int
    tree: MerkleTree
    records: List[BatchRecordRef]
    tx_hash: str
    block_number: int
    path: Path
    # Time to hash the leaves and build the tree.
    build_ms: float
    # TxReceiptInfo from the default sender, or what a custom sender measured.
    measurement: Any = None

    @property
    def root(self) -> str:
        return to_hex(self.tree.root)

    @property
    def count(self) -> int:
        return len(self.records)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _leaf_rows(records: Sequence[BatchRecordRef]) -> List[dict]:
    return [{"index": r.index, "input_hash": r.input_hash, "output_hash": r.output_hash}
            for r in records]


def anchor_batch(
    bc: BlockchainService,
    model_id: int,
    records: Sequence[BatchRecordRef],
    *,
    sender: Optional[Sender] = None,
) -> AnchoredBatch:
    """Anchor *records* of *model_id* as one batch and keep its batch file.

    Raises before anything is sent when the records are malformed or the node
    refuses the call (``TransactionWouldRevert``). Any failure after the
    pending file is written leaves that file in place.
    """
    model_id = int(model_id)
    if model_id <= 0:
        raise ValueError("A batch needs a model id (> 0)")
    records = _checked_records(records)
    started = time.perf_counter()
    tree = build_batch_tree(model_id, records)
    build_ms = (time.perf_counter() - started) * 1000
    root = to_hex(tree.root)

    state = bc.ctx.state.batches
    pending = state.path(f"pending_{root[2:]}.json")
    doc = {
        "format": FILE_FORMAT,
        "network": bc.profile.key,
        "chain_id": bc.profile.chain_id,
        "contract": bc.deployment.inference,
        "status": STATUS_PENDING,
        "model_id": model_id,
        "root": root,
        "count": len(records),
        "submitter": bc.address,
        "tx_hash": None,
        "created_at_utc": _utc_now(),
        "submitted_at_utc": None,
        "leaf_encoding": list(merkle.LEAF_ENCODING),
        "leaves": _leaf_rows(records),
    }
    _write_json(pending, doc)

    def on_submitted(tx_hash: str) -> None:
        if doc["tx_hash"] is None:
            doc["tx_hash"] = tx_hash
            doc["submitted_at_utc"] = _utc_now()
            _write_json(pending, doc)

    call = bc.store_batch_root_call(root, len(records), model_id)
    sent = (sender or service_sender(bc))(call, on_submitted)
    on_submitted(sent.tx_hash)
    if not receipt_succeeded(sent.receipt):
        doc["status"] = STATUS_REVERTED
        _write_json(pending, doc)
        raise RuntimeError(
            f"Batch root transaction reverted: {sent.tx_hash} (kept {pending.name})")

    batch_id = bc.batch_id_from_receipt(sent.receipt)
    block_number = int(sent.receipt["blockNumber"])
    anchored = {
        "format": FILE_FORMAT,
        "network": doc["network"],
        "chain_id": doc["chain_id"],
        "contract": doc["contract"],
        "status": STATUS_ANCHORED,
        "batch_id": batch_id,
        "model_id": model_id,
        "root": root,
        "count": len(records),
        "submitter": doc["submitter"],
        "tx_hash": sent.tx_hash,
        "block_number": block_number,
        "created_at_utc": doc["created_at_utc"],
        "submitted_at_utc": doc["submitted_at_utc"],
        "anchored_at_utc": _utc_now(),
        "leaf_encoding": doc["leaf_encoding"],
        "leaves": doc["leaves"],
    }
    path = state.path(f"batch_{batch_id}.json")
    _write_json(path, anchored)
    pending.unlink(missing_ok=True)
    return AnchoredBatch(
        batch_id=batch_id,
        model_id=model_id,
        tree=tree,
        records=records,
        tx_hash=sent.tx_hash,
        block_number=block_number,
        path=path,
        build_ms=build_ms,
        measurement=sent.measurement,
    )


# ----------------------------------------------------------------------
# Reading and verifying
# ----------------------------------------------------------------------

@dataclass
class StoredBatch:
    """An anchored batch as its batch file describes it."""

    batch_id: int
    model_id: int
    root: str
    records: List[BatchRecordRef]
    tx_hash: str
    block_number: int
    path: Path

    @property
    def count(self) -> int:
        return len(self.records)

    def tree(self) -> MerkleTree:
        return build_batch_tree(self.model_id, self.records)


def load_batch(ctx: NetworkContext, batch_id: int) -> StoredBatch:
    """Read ``batch_<id>.json`` of *ctx*'s network."""
    batch_id = int(batch_id)
    name = f"batch_{batch_id}.json"
    path = ctx.state.batches.find(name)
    if path is None:
        raise FileNotFoundError(
            f"No batch file for batch {batch_id} on {ctx.profile.key} "
            f"(expected {ctx.state.batches.path(name)}). Batch files stay on the "
            f"machine that anchored the batch.")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != FILE_FORMAT:
        raise ValueError(f"{path.name}: unknown batch file format {doc.get('format')!r}")
    if doc.get("status") != STATUS_ANCHORED or int(doc.get("batch_id", -1)) != batch_id:
        raise ValueError(f"{path.name} is not the anchored batch {batch_id}")
    records = _checked_records([
        BatchRecordRef(int(leaf["index"]), leaf["input_hash"], leaf["output_hash"])
        for leaf in doc.get("leaves", [])])
    if len(records) != int(doc["count"]):
        raise ValueError(f"{path.name}: {len(records)} leaves, but count is {doc['count']}")
    return StoredBatch(
        batch_id=batch_id,
        model_id=int(doc["model_id"]),
        root=doc["root"],
        records=records,
        tx_hash=doc.get("tx_hash") or "",
        block_number=int(doc.get("block_number") or 0),
        path=path,
    )


@dataclass(frozen=True)
class BatchVerification:
    batch_id: int
    index: int
    # The proof checked here against the root read from the chain.
    in_app: bool
    # The contract's verdict (verifyBatchRecord via eth_call).
    on_chain: bool
    root: str
    model_id: int
    count: int
    leaf: str
    proof: Tuple[str, ...]
    # Root, model id and count of the batch file equal the chain's.
    file_matches_chain: bool

    @property
    def verified(self) -> bool:
        return self.in_app and self.on_chain

    @property
    def proof_length(self) -> int:
        return len(self.proof)

    @property
    def proof_bytes(self) -> int:
        return merkle.proof_size_bytes(self.proof)


def verify_batched_record(
    bc: BlockchainService,
    batch: StoredBatch,
    index: int,
    input_hash: str,
    output_hash: str,
) -> BatchVerification:
    """Check that record *index* of *batch* has these hashes, in the app and on chain.

    The proof comes from the batch file. The app checks it against the root
    and model id the chain holds, never the file's, exactly as the contract
    does; a stale or edited file therefore fails rather than vouching for
    itself.
    """
    index = int(index)
    if not 0 <= index < batch.count:
        raise IndexError(
            f"Batch {batch.batch_id} has no record {index}: its file holds "
            f"{batch.count} records (0..{batch.count - 1})")
    chain = bc.get_batch(batch.batch_id)
    proof = batch.tree().proof(index)
    leaf = leaf_hash(chain.model_id, index, input_hash, output_hash)
    in_app = index < int(chain.count) and merkle.verify(chain.root, leaf, proof)
    proof_hex = tuple(to_hex(p) for p in proof)
    on_chain = bc.verify_batch_record(batch.batch_id, index, input_hash, output_hash, proof_hex)
    return BatchVerification(
        batch_id=batch.batch_id,
        index=index,
        in_app=in_app,
        on_chain=bool(on_chain),
        root=to_hex(to_bytes32(chain.root)),
        model_id=int(chain.model_id),
        count=int(chain.count),
        leaf=to_hex(leaf),
        proof=proof_hex,
        file_matches_chain=(
            normalize_hash(batch.root) == normalize_hash(chain.root)
            and batch.model_id == int(chain.model_id)
            and batch.count == int(chain.count)),
    )
