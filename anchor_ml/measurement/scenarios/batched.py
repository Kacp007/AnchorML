"""
Scenario XIII, batched anchoring: k inference records under one Merkle root.

A cell is one batch of k synthetic records (random query/answer hashes drawn
from the visit's ``random.Random``, so a seed reproduces the batches). Each
repetition goes through the app's batch path, ``batches.anchor_batch``: leaf
hashing and tree build, the pending batch file, ``storeBatchRoot`` (sent and
measured by the harness probe) and the final ``batch_<id>.json``. It then
proves every record:

* ``proof_gen_us``: all k proofs from the tree, mean per proof; their sizes
  give ``proof_bytes_mean`` and ``proof_bytes_max`` (32 bytes per hash);
* ``verify_app_us``: in-app verification of every record, mean per proof.
  Like the contract's ``verifyBatchRecord`` it hashes the leaf from the
  record and folds the proof up to the root;
* ``verify_chain_ms``: ``verifyBatchRecord`` by ``eth_call``, mean per call.
  Every record on a local node; on public networks at most
  :data:`PUBLIC_CHAIN_CHECKS`, drawn from the visit's ``random.Random`` and
  always including a deepest leaf (longest proof), to spare rate-limited RPCs;
* ``verify_gas``: ``eth_estimateGas`` of ``verifyBatchRecord`` for that
  deepest leaf, i.e. a standalone transaction (21,000 intrinsic gas and the
  calldata included).

Any proof rejected in the app or on chain aborts the run: it is a correctness
failure, not a measurement.

The root transaction is the repetition's unit row. ``root_gas``,
``gas_per_record`` (root_gas / k), ``cost_eth`` and ``inclusion_ms`` are
known at the receipt; ``safe_ms`` and ``finality_ms`` are read when the run
ends, after the finality wait.

Not measured: a batched record's wait for its batch to fill, about
(k - 1) / (2 lambda) at lambda records per second; it depends on traffic.
"""

from __future__ import annotations

import random
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

from anchor_ml.anchoring import merkle
from anchor_ml.anchoring.batches import anchor_batch, index_records
from anchor_ml.measurement.preflight import PlannedCall
from anchor_ml.measurement.probe import TxProbe
from anchor_ml.measurement.synthetic import random_hash, SetupModel
from anchor_ml.measurement.transactions import safe_sources, TX_COLUMNS
from anchor_ml.measurement.registry import ScenarioOptions, register
from anchor_ml.measurement.runner import CELL_COLUMNS, REPETITION, Cell, Metric, RepetitionResult, Scenario

DEFAULT_KS = (1, 10, 100, 1000)
PARAM = "storeBatchRoot"
# On-chain proof checks per batch on public networks.
PUBLIC_CHAIN_CHECKS = 10


class VerificationFailed(RuntimeError):
    """A proof of a freshly anchored record was rejected."""


def _rng_hash(rng: random.Random) -> str:
    while True:
        value = rng.getrandbits(256)
        if value:
            return f"0x{value:064x}"


def chain_sample(proof_lengths: Sequence[int], rng: random.Random,
                 limit: Optional[int]) -> Tuple[List[int], int]:
    """Indexes to verify on chain, and the deepest one among them.

    One deepest leaf is drawn from *rng*; with a *limit* below the batch size
    the others are a random sample of the remaining records.
    """
    longest = max(proof_lengths)
    deepest = rng.choice([i for i, n in enumerate(proof_lengths) if n == longest])
    if limit is None or len(proof_lengths) <= limit:
        return list(range(len(proof_lengths))), deepest
    others = [i for i in range(len(proof_lengths)) if i != deepest]
    return sorted([deepest] + rng.sample(others, limit - 1)), deepest


def _root_safe_sources(reps: Sequence[RepetitionResult]) -> str:
    return safe_sources([u for r in reps for u in r.units])


class BatchedScenario(Scenario):
    key = "batched"
    default_repetitions = 30
    # One unmeasured root (k = 1) first: the very first root on a fresh
    # contract also pays for the cold batchCount and userBatches slots.
    warmup_runs = 1
    metrics = (
        Metric("root_gas", "gas", level=REPETITION, digits=1),
        Metric("gas_per_record", "gas", level=REPETITION, digits=1),
        Metric("cost_eth", "ETH", level=REPETITION, digits=9),
        Metric("inclusion_ms", "ms", level=REPETITION, digits=1),
        Metric("safe_ms", "ms", level=REPETITION, digits=1, note=_root_safe_sources),
        Metric("finality_ms", "ms", level=REPETITION, digits=1),
        Metric("build_ms", "ms", level=REPETITION, digits=3),
        Metric("proof_gen_us", "us", level=REPETITION, digits=2),
        Metric("proof_bytes_mean", "bytes", level=REPETITION, digits=1),
        Metric("proof_bytes_max", "bytes", level=REPETITION, digits=0),
        Metric("verify_app_us", "us", level=REPETITION, digits=2),
        Metric("verify_chain_ms", "ms", level=REPETITION, digits=3),
        Metric("verify_gas", "gas", level=REPETITION, digits=0,
               note=lambda reps: "eth_estimateGas, deepest leaf, standalone tx"),
    )
    raw_columns = CELL_COLUMNS + ["warmup"] + [
        c for c in TX_COLUMNS if c not in ("run_id", "warmup")]
    repetition_columns = ("batch_id", "tx_hash", "chain_checks", "deepest_index")

    def __init__(self, bc, *, ks: Optional[Sequence[int]] = None,
                 model_id: Optional[int] = None, run_id: Optional[str] = None):
        super().__init__(run_id)
        self.bc = bc
        self.ks = sorted({int(k) for k in (ks or DEFAULT_KS)})
        if not self.ks or self.ks[0] < 1:
            raise ValueError("Batch sizes must be positive integers")
        self.model = SetupModel(bc, self.key, self.run_id, model_id)
        self.chain_check_limit = PUBLIC_CHAIN_CHECKS if bc.profile.is_public else None

    @property
    def model_id(self) -> Optional[int]:
        return self.model.model_id

    def cells(self) -> List[Cell]:
        return [Cell(PARAM, k) for k in self.ks]

    def planned_calls(self, repetitions: int) -> List[PlannedCall]:
        root = self.bc.store_batch_root_call(random_hash(), max(self.ks), self.model_id or 1)
        count = len(self.ks) * repetitions + self.warmup_runs
        return [PlannedCall(PARAM, root, count)] + self.model.planned_calls()

    def setup(self, probe: TxProbe, log: Callable[[str], None]) -> None:
        self.model.register(log)

    def warmup(self, probe: TxProbe, log: Callable[[str], None]) -> List[Tuple[Optional[Cell], Any]]:
        units = []
        for i in range(self.warmup_runs):
            records = index_records([(random_hash(), random_hash())])
            anchored = anchor_batch(self.bc, self.model_id, records,
                                    sender=probe.sender(op=PARAM, iteration=i, warmup=True))
            units.append((None, anchored.measurement))
        return units

    def run_repetition(self, probe: TxProbe, cell: Cell, repetition: int,
                       rng: random.Random) -> RepetitionResult:
        k = cell.k
        records = index_records((_rng_hash(rng), _rng_hash(rng)) for _ in range(k))
        anchored = anchor_batch(self.bc, self.model_id, records,
                                sender=probe.sender(op=PARAM, iteration=repetition))
        root_tx = anchored.measurement
        tree = anchored.tree
        model_id = anchored.model_id
        records = anchored.records

        started = time.perf_counter()
        proofs = [tree.proof(i) for i in range(k)]
        proof_gen_us = (time.perf_counter() - started) * 1e6 / k
        sizes = [merkle.proof_size_bytes(p) for p in proofs]

        root = tree.root
        started = time.perf_counter()
        in_app = [merkle.verify(root, merkle.leaf_hash(model_id, r.index, r.input_hash,
                                                       r.output_hash), proof)
                  for r, proof in zip(records, proofs)]
        verify_app_us = (time.perf_counter() - started) * 1e6 / k
        rejected = [i for i, ok in enumerate(in_app) if not ok]
        if rejected:
            raise VerificationFailed(
                f"batch {anchored.batch_id}: in-app proof rejected for records {rejected[:10]}")

        checked, deepest = chain_sample([len(p) for p in proofs], rng, self.chain_check_limit)
        hex_proofs = {i: [merkle.to_hex(h) for h in proofs[i]] for i in checked}
        started = time.perf_counter()
        on_chain = [self.bc.verify_batch_record(anchored.batch_id, i, records[i].input_hash,
                                                records[i].output_hash, hex_proofs[i])
                    for i in checked]
        verify_chain_ms = (time.perf_counter() - started) * 1000 / len(checked)
        rejected = [i for i, ok in zip(checked, on_chain) if not ok]
        if rejected:
            raise VerificationFailed(
                f"batch {anchored.batch_id}: verifyBatchRecord returned false for "
                f"records {rejected[:10]}")
        verify_gas = self.bc.estimate_gas(self.bc.verify_batch_record_call(
            anchored.batch_id, deepest, records[deepest].input_hash,
            records[deepest].output_hash, hex_proofs[deepest]))

        root_gas = root_tx.gas_used
        return RepetitionResult(
            metrics={
                "root_gas": root_gas,
                "gas_per_record": root_gas / k,
                "cost_eth": root_tx.cost_eth,
                "inclusion_ms": root_tx.inclusion_ms,
                "safe_ms": lambda: root_tx.safe_ms,
                "finality_ms": lambda: root_tx.finality_ms,
                "build_ms": anchored.build_ms,
                "proof_gen_us": proof_gen_us,
                "proof_bytes_mean": sum(sizes) / k,
                "proof_bytes_max": max(sizes),
                "verify_app_us": verify_app_us,
                "verify_chain_ms": verify_chain_ms,
                "verify_gas": verify_gas,
            },
            units=[root_tx],
            info={"batch_id": anchored.batch_id, "tx_hash": anchored.tx_hash,
                  "chain_checks": len(checked), "deepest_index": deepest},
            log=(f"batch {anchored.batch_id}: root gas {root_gas} "
                 f"({root_gas / k:.0f}/record), build {anchored.build_ms:.2f} ms, "
                 f"{len(checked)} proofs verified on chain"),
        )


@register("batched", "XIII: k records anchored under one Merkle root, proofs verified")
def build(bc, options: ScenarioOptions) -> BatchedScenario:
    return BatchedScenario(bc, ks=options.ks, model_id=options.model_id,
                           run_id=options.run_id)
