"""
Scenario XIV, differential overhead: what auditing adds to one inference.

For one model artifact and one fixed query, four cumulative variants of the
inference pipeline, each executed in full, plus a cold inference:

* V0c: inference with the model loaded from disk first: the app's model
  cache is cleared before the variant (outside the timed code), so this is
  loading plus prediction; the operating system's file cache stays warm;
* V0: inference only (``InferenceService.infer``, the app's local path) with
  the model already loaded, as the app answers every query after its first;
* V1: V0 + the record's salted hashes, as ``InferenceService.run`` makes
  them: two fresh 32-byte salts, SHA-256(salt || text) of the query and of
  the answer, and the salt file written and flushed to disk;
* V2: V1 + ``storeRecord``, sent through the run's transaction probe, up to
  the receipt;
* V3: V2 + ``recordAudit`` with the payload of the app's automatic audit
  (``canonical_json(report)``, score 100, ``sha256_json(report)``, passed).
  The report's details (tx hash, both hashes) have a fixed length, so the
  audit's calldata size never changes; its gas varies only by the 12 gas a
  zero byte of the report hash saves.

Every repetition runs all five in an order drawn from its ``random.Random``
(kept in ``variant_order``), and the overhead of each step is a paired
difference within the repetition: ``d_load_ms`` = V0c - V0, ``d_hash_ms`` =
V1 - V0, ``d_store_ms`` = V2 - V1, ``d_audit_ms`` = V3 - V2. V0c reloads the
model into the cache, so the variant after it is warm again. Pairing removes the drift between
repetitions (caches, node load) from the differences. Each step is also
timed where it runs (unit level: ``hash_ms``, ``store_ms``, ``audit_ms``),
because a microsecond step cannot be resolved as a difference of two
inference times. V1's step is split in two: ``hash_ms`` (salts and hashes)
and ``salt_store_ms`` (the salt file).

One run measures one artifact (the cell's subject); ``anchor-ml measure run``
runs the scenario once per ``--artifact``. Setup registers the artifact
with its real hash; the warm-up is three full V3 pipelines.

The actions are the measurement operations (``ops``); the variant and step
times are clock reads around them.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from anchor_ml.core.hashing import sha256_directory, sha256_file
from anchor_ml.measurement import ops
from anchor_ml.measurement.preflight import PlannedCall
from anchor_ml.measurement.probe import TxProbe
from anchor_ml.measurement.synthetic import random_hash
from anchor_ml.measurement.registry import ScenarioOptions, register
from anchor_ml.measurement.runner import (
    CELL_COLUMNS,
    REPETITION,
    Cell,
    Metric,
    RepetitionResult,
    Scenario,
    new_run_id,
)

PARAM = "pipeline"
COLD = "V0c"
VARIANTS = (COLD, "V0", "V1", "V2", "V3")
# How far down the pipeline a variant goes: 0 inference, 1 hashing,
# 2 storeRecord, 3 recordAudit.
LEVEL = {COLD: 0, "V0": 0, "V1": 1, "V2": 2, "V3": 3}
QUERY = ("A quiet, beautifully acted film with a clever script; "
         "I would happily watch it again.")
# Training-matrix outputs (rows S2 and H1), looked up in the active network's
# models folder when no --artifact is given.
DEFAULT_ARTIFACTS = (
    "matrix_logreg_s2000_v1.0.0.joblib",
    "matrix_distilbert_s400_v1.0.0",
)
WARMUP_PIPELINES = 3

UNIT_COLUMNS = ["variant", "order", "answer", "total_ms", "infer_ms", "hash_ms",
                "salt_store_ms", "store_ms", "audit_ms", "send_ms", "store_tx", "store_gas",
                "audit_tx", "audit_gas", "stored_records"]


def resolve_artifact(path: Path, root: Path) -> Path:
    """*path* as given, or relative to the repository root; must exist."""
    path = Path(path)
    resolved = path if path.is_absolute() else root / path
    if not (resolved.is_file() or resolved.is_dir()):
        raise FileNotFoundError(f"Model artifact not found: {resolved}")
    return resolved


def default_artifacts(ctx) -> List[Path]:
    """The default artifacts in the network's models folder; all must exist."""
    found, missing = [], []
    for name in DEFAULT_ARTIFACTS:
        path = ctx.state.models.find(name)
        (found if path else missing).append(path or name)
    if missing:
        raise FileNotFoundError(
            f"Default artifact(s) {', '.join(missing)} not found in {ctx.state.models.primary}: "
            f"train them with `anchor-ml --network {ctx.network} training-matrix --only S2,H1` "
            "or pass --artifact PATH.")
    return found


def artifact_hash(path: Path) -> str:
    """The artifact hash the app registers: a file, or a canonical model folder."""
    if path.is_dir():
        return sha256_directory(path, canonical_artifact=True)
    return sha256_file(path)


def audit_report(model_id: int, tx_hash: str, input_hash: str, output_hash: str) -> Dict[str, Any]:
    """The report of the app's automatic audit of an inference record."""
    return {
        "operation": "inference",
        "model_id": int(model_id),
        "passed": True,
        "details": {"tx_hash": tx_hash, "input_hash": input_hash, "output_hash": output_hash},
    }


def _ms(start: float, end: float) -> float:
    # Nanosecond resolution: the hashing step takes microseconds.
    return round((end - start) * 1000, 6)


class OverheadScenario(Scenario):
    key = "overhead"
    default_repetitions = 30
    warmup_runs = WARMUP_PIPELINES
    metrics = (
        Metric("v0_cold_ms", "ms", level=REPETITION, digits=2,
               note=lambda reps: "model loaded from disk, then inference"),
        Metric("v0_ms", "ms", level=REPETITION, digits=2,
               note=lambda reps: "app's local inference path, model cached"),
        Metric("v1_ms", "ms", level=REPETITION, digits=2),
        Metric("v2_ms", "ms", level=REPETITION, digits=2),
        Metric("v3_ms", "ms", level=REPETITION, digits=2),
        Metric("d_load_ms", "ms", level=REPETITION, digits=3, note=lambda reps: "V0c - V0"),
        Metric("d_hash_ms", "ms", level=REPETITION, digits=3, note=lambda reps: "V1 - V0"),
        Metric("d_store_ms", "ms", level=REPETITION, digits=3, note=lambda reps: "V2 - V1"),
        Metric("d_audit_ms", "ms", level=REPETITION, digits=3, note=lambda reps: "V3 - V2"),
        Metric("v2_send_ms", "ms", level=REPETITION, digits=2,
               note=lambda reps: "V2 until storeRecord is submitted"),
        Metric("store_gas", "gas", level=REPETITION, digits=0),
        Metric("audit_gas", "gas", level=REPETITION, digits=0),
        # The steps themselves, timed inside every variant that runs them.
        # Hashing takes microseconds, below what V1 - V0 can resolve next to
        # the inference's own spread.
        Metric("hash_ms", "ms", digits=4,
               note=lambda units: "salts and salted hashes, in V1-V3"),
        Metric("salt_store_ms", "ms", digits=4,
               note=lambda units: "salt file written and flushed, in V1-V3"),
        Metric("store_ms", "ms", digits=2, note=lambda units: "storeRecord step in V2-V3"),
        Metric("audit_ms", "ms", digits=2, note=lambda units: "recordAudit step in V3"),
    )
    raw_columns = CELL_COLUMNS + ["warmup"] + UNIT_COLUMNS
    repetition_columns = ("variant_order", "answer", "model_id", "artifact_sha256")

    def __init__(self, bc, *, artifact: Path, model_id: Optional[int] = None,
                 run_id: Optional[str] = None, inference=None):
        super().__init__(run_id)
        self.bc = bc
        self.artifact = resolve_artifact(artifact, bc.ctx.root)
        self.subject = self.artifact.name
        self.model_id = model_id
        self.artifact_sha256 = ""
        if inference is None:
            from anchor_ml.inference import InferenceService
            inference = InferenceService()
        self.inference = inference
        self.salt_store = bc.ctx.state.record_salts

    def cells(self) -> List[Cell]:
        return [Cell(PARAM, 1, self.subject)]

    # -- cost estimate and setup ---------------------------------------

    def _register_fields(self, model_hash: str) -> Dict[str, Any]:
        return dict(
            model_name=f"overhead-{self.subject}",
            model_version=self.run_id,
            model_hash=model_hash,
            training_params='{"benchmark":"overhead"}',
            model_type="benchmark",
            description="Differential overhead scenario: the measured artifact.",
        )

    def planned_calls(self, repetitions: int) -> List[PlannedCall]:
        pipelines = repetitions + self.warmup_runs
        model_id = self.model_id or 1
        sample_in, sample_out = random_hash(), random_hash()
        store = self.bc.store_inference_call(model_id, sample_in, sample_out)
        report = audit_report(model_id, random_hash(), sample_in, sample_out)
        audit = self.bc.record_audit_call(**ops.audit_payload(model_id, report))
        planned = [
            # V2 and V3 each anchor the record; warm-up pipelines are V3.
            PlannedCall("storeRecord", store, 2 * repetitions + self.warmup_runs),
            PlannedCall("recordAudit", audit, pipelines),
        ]
        if self.model_id is None:
            call = self.bc.register_model_call(**self._register_fields(random_hash()))
            planned.append(PlannedCall("registerModel", call, 1))
        return planned

    def setup(self, probe: TxProbe, log: Callable[[str], None]) -> None:
        log(f"Hashing {self.artifact}...")
        self.artifact_sha256 = artifact_hash(self.artifact)
        log(f"  sha256 {self.artifact_sha256}")
        if self.model_id is None:
            log("Registering the artifact...")
            result = self.bc.register_model(**self._register_fields(self.artifact_sha256))
            self.model_id = int(result["model_id"])
            log(f"  model id {self.model_id} (tx {result['tx_hash']})")

    def warmup(self, probe: TxProbe, log: Callable[[str], None]) -> List[Tuple[Optional[Cell], Any]]:
        cell = self.cells()[0]
        return [(cell, self.execute(probe, "V3", order=i, warmup=True))
                for i in range(self.warmup_runs)]

    # -- one pipeline --------------------------------------------------

    def execute(self, probe: TxProbe, variant: str, *, order: int = 0, iteration: int = 0,
                warmup: bool = False) -> Dict[str, Any]:
        """Run *variant* (one of :data:`VARIANTS`) once; its timings as a unit row.

        Only the pipeline runs between the clock reads; the row is built
        afterwards.
        """
        level = LEVEL[variant]
        stored_records = probe.stored_records
        if variant == COLD:
            self.inference.clear_model_cache()
        t0 = time.perf_counter()
        answer = ops.infer_local(self.inference, str(self.artifact), QUERY).value
        t_infer = end = time.perf_counter()
        if level >= 1:
            salted = ops.hash_record(QUERY, answer).value
            t_salted = time.perf_counter()
            ops.store_salts(self.salt_store, salted, self.model_id)
            t_hash = end = time.perf_counter()
            input_hash, output_hash = salted.input_hash, salted.output_hash
        if level >= 2:
            stored = ops.anchor_record(probe, self.model_id, input_hash, output_hash,
                                       iteration=iteration, warmup=warmup)
            t_store = end = time.perf_counter()
        if level >= 3:
            report = audit_report(self.model_id, stored.tx_hash, input_hash, output_hash)
            audited = ops.record_audit(probe, self.model_id, report,
                                       iteration=iteration, warmup=warmup)
            end = time.perf_counter()

        row: Dict[str, Any] = {"variant": variant, "order": order, "answer": answer,
                               "infer_ms": _ms(t0, t_infer), "total_ms": _ms(t0, end),
                               "stored_records": stored_records}
        if level >= 1:
            row["hash_ms"] = _ms(t_infer, t_salted)
            row["salt_store_ms"] = _ms(t_salted, t_hash)
        if level >= 2:
            row.update(store_ms=_ms(t_hash, t_store), store_tx=stored.tx_hash,
                       store_gas=stored.gas_used,
                       # Up to eth_sendRawTransaction returning (the ABI
                       # encoding of the call, microseconds, is not included).
                       send_ms=round(_ms(t0, t_hash) + stored.sign_ms + stored.submit_rpc_ms, 6))
        if level >= 3:
            row.update(audit_ms=_ms(t_store, end), audit_tx=audited.tx_hash,
                       audit_gas=audited.gas_used)
        return row

    def run_repetition(self, probe: TxProbe, cell: Cell, repetition: int,
                       rng: random.Random) -> RepetitionResult:
        order = rng.sample(VARIANTS, len(VARIANTS))
        rows = {variant: self.execute(probe, variant, order=i, iteration=repetition)
                for i, variant in enumerate(order)}
        v = {variant: rows[variant]["total_ms"] for variant in VARIANTS}
        answers = sorted({row["answer"] for row in rows.values()})
        return RepetitionResult(
            metrics={
                "v0_cold_ms": v[COLD],
                "v0_ms": v["V0"], "v1_ms": v["V1"], "v2_ms": v["V2"], "v3_ms": v["V3"],
                "d_load_ms": v[COLD] - v["V0"],
                "d_hash_ms": v["V1"] - v["V0"],
                "d_store_ms": v["V2"] - v["V1"],
                "d_audit_ms": v["V3"] - v["V2"],
                "v2_send_ms": rows["V2"]["send_ms"],
                "store_gas": rows["V2"]["store_gas"],
                "audit_gas": rows["V3"]["audit_gas"],
            },
            units=[rows[variant] for variant in order],
            info={"variant_order": ",".join(order),
                  "answer": "|".join(answers), "model_id": self.model_id,
                  "artifact_sha256": self.artifact_sha256},
            log=" ".join(f"{variant} {v[variant]:.1f}" for variant in VARIANTS) + " ms",
        )


@register("overhead", "XIV: audit variants V0c, V0-V3 of one inference, once per --artifact")
def build(bc, options: ScenarioOptions) -> List[OverheadScenario]:
    artifacts: Sequence[Path] = options.artifacts or default_artifacts(bc.ctx)
    if options.model_id is not None and len(artifacts) > 1:
        raise ValueError("--model-id names one registered artifact; give one --artifact")
    base = options.run_id or new_run_id()
    return [
        OverheadScenario(bc, artifact=artifact, model_id=options.model_id,
                         run_id=base if len(artifacts) == 1 else f"{base}-{i + 1}")
        for i, artifact in enumerate(artifacts)
    ]
