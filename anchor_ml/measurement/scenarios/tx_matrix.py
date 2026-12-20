"""
Scenario XII, the transaction matrix: ``registerModel`` and ``storeRecord``.

Each operation is a cell of size 1; every repetition sends one transaction
per operation, in a seeded random order, **sequentially**: each transaction
waits for inclusion before the next is signed, so latencies are isolated and
no nonce contention distorts them. Gas, cost, time to inclusion, to ``safe``
and to ``finalized`` are unit-level metrics (one unit = one transaction).
Payloads have a fixed size, so calldata and gas stay constant across runs.
"""

from __future__ import annotations

import random
from enum import Enum
from typing import Callable, List, Optional, Sequence, Tuple

from anchor_ml.measurement.preflight import PlannedCall

from anchor_ml.measurement.probe import TxProbe

from anchor_ml.measurement.synthetic import random_hash

from anchor_ml.measurement.transactions import safe_sources, TX_COLUMNS, TxMeasurement
from anchor_ml.measurement.registry import ScenarioOptions, register
from anchor_ml.measurement.runner import Cell, Metric, RepetitionResult, Scenario


class Operation(str, Enum):
    REGISTER = "register"
    STORE = "store"

    @property
    def label(self) -> str:
        return {"register": "registerModel", "store": "storeRecord"}[self.value]


OPS = tuple(Operation)
_BY_LABEL = {op.label: op for op in OPS}

# Fixed-width payload pieces keep calldata (and so gas) constant across runs.
_PARAMS_JSON = (
    '{"benchmark":"tx-matrix","framework":"sklearn","task":"classification",'
    '"hyperparameters":{"n_estimators":100,"max_depth":8,"random_state":42}}'
)
_DESCRIPTION = "Transaction matrix record (synthetic payload, fixed size)."

METRICS = (
    Metric("gas_used", "gas", digits=1),
    Metric("cost_eth", "ETH", digits=9),
    Metric("inclusion_ms", "ms", digits=1),
    Metric("inclusion_block_s", "s", digits=2),
    Metric("safe_ms", "ms", digits=1, note=safe_sources),
    Metric("finality_ms", "ms", digits=1),
)


class TxMatrixScenario(Scenario):
    key = "tx_matrix"
    default_repetitions = 50
    metrics = METRICS
    # One raw row per transaction, in the column layout of earlier tx-matrix results.
    raw_columns = TX_COLUMNS

    def __init__(self, bc, *, ops: Sequence[Operation] = OPS, model_id: Optional[int] = None,
                 warmup: int = 1, run_id: Optional[str] = None):
        super().__init__(run_id)
        if not ops:
            raise ValueError("Choose at least one operation")
        self.bc = bc
        self.ops = [op for op in OPS if op in ops]
        self.model_id = model_id
        self.warmup_runs = max(0, int(warmup))

    # -- payloads ------------------------------------------------------

    def register_call(self, iteration: int, warmup: bool = False):
        # Warm-up and measured transactions get distinct versions, so every
        # model the run registers is identifiable on-chain.
        suffix = "-warmup" if warmup else ""
        return self.bc.register_model_call(
            model_name=f"txmatrix-{self.run_id}",
            model_version=f"1.0.{iteration:04d}{suffix}",
            model_hash=random_hash(),
            dataset_hash=random_hash(),
            training_params=_PARAMS_JSON,
            accuracy=9000,
            model_type="benchmark",
            description=_DESCRIPTION,
            provenance_hash=random_hash(),
        )

    def store_call(self, model_id: Optional[int] = None):
        return self.bc.store_inference_call(model_id or self.model_id or 1,
                                            random_hash(), random_hash())

    def _call_for(self, op: Operation, iteration: int, warmup: bool = False):
        if op is Operation.REGISTER:
            return self.register_call(iteration, warmup)
        return self.store_call()

    @property
    def _needs_setup_model(self) -> bool:
        return Operation.STORE in self.ops and self.model_id is None

    # -- scenario ------------------------------------------------------

    def cells(self) -> List[Cell]:
        return [Cell(op.label) for op in self.ops]

    def planned_calls(self, repetitions: int) -> List[PlannedCall]:
        planned = [PlannedCall(op.label, self._call_for(op, 0), repetitions + self.warmup_runs)
                   for op in self.ops]
        if self._needs_setup_model:
            # One extra registerModel creates the model storeRecord points at.
            planned.append(PlannedCall(Operation.REGISTER.label, self.register_call(0), 1))
        return planned

    def setup(self, probe: TxProbe, log: Callable[[str], None]) -> None:
        if not self._needs_setup_model:
            return
        log("Registering the model that storeRecord will reference...")
        result = self.bc.register_model(
            model_name=f"txmatrix-{self.run_id}",
            model_version="setup",
            model_hash=random_hash(),
            training_params=_PARAMS_JSON,
            accuracy=9000,
            model_type="benchmark",
            description=_DESCRIPTION,
        )
        log(f"  model id {result['model_id']} (tx {result['tx_hash']})")
        self.model_id = int(result["model_id"])

    def warmup(self, probe: TxProbe, log: Callable[[str], None]) -> List[Tuple[Cell, TxMeasurement]]:
        units = []
        for cell in self.cells():
            op = _BY_LABEL[cell.param]
            for i in range(self.warmup_runs):
                m = probe.measure(self._call_for(op, i, warmup=True), op=op.value,
                                  iteration=i, warmup=True)
                log(f"  [warm-up] {cell.label}: {_describe(m)}")
                units.append((cell, m))
        return units

    def run_repetition(self, probe: TxProbe, cell: Cell, repetition: int,
                       rng: random.Random) -> RepetitionResult:
        op = _BY_LABEL[cell.param]
        m = probe.measure(self._call_for(op, repetition), op=op.value, iteration=repetition)
        return RepetitionResult(units=[m], log=_describe(m))


def _describe(m: TxMeasurement) -> str:
    return f"{m.status} block {m.block_number} gas {m.gas_used} inclusion {m.inclusion_ms:.0f} ms"


@register("tx_matrix", "XII: registerModel and storeRecord, one transaction per cell")
def build(bc, options: ScenarioOptions) -> TxMatrixScenario:
    ops = OPS
    if options.ops is not None:
        known = {op.value: op for op in OPS}
        unknown = [name for name in options.ops if name not in known]
        if unknown or not options.ops:
            raise ValueError(f"Unknown --ops {unknown}; choose from {', '.join(sorted(known))}")
        ops = [known[name] for name in options.ops]
    return TxMatrixScenario(bc, ops=ops, model_id=options.model_id, run_id=options.run_id)
