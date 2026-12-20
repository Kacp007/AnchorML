"""
Scenario XI, sequential anchoring: series of ``storeRecord`` through the app.

A cell is a series of k inference records anchored one at a time, each
waiting for its receipt before the next is signed. Every record is the
``anchor_record`` operation: the app's ``storeRecord`` call
(``BlockchainService.store_inference_call``), signed and sent by the
service's own path through the run's transaction probe. Each record gets
random query/answer hashes. The series is timed with ``perf_counter`` from
before the first call to after the last receipt.

Repetition-level metrics describe the whole series (``series_ms``,
``time_per_record_ms`` = series_ms / k, ``gas_per_record`` = mean gas); the
unit rows are the transactions, in the probe's row schema (``iteration`` is
the record's position in its series).

Sequential sending understates the throughput of individual anchoring (no
pipelined nonces); time results carry that caveat.
"""

from __future__ import annotations

import random
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

from anchor_ml.measurement import ops
from anchor_ml.measurement.preflight import PlannedCall
from anchor_ml.measurement.probe import TxProbe
from anchor_ml.measurement.registry import ScenarioOptions, register
from anchor_ml.measurement.runner import CELL_COLUMNS, REPETITION, Cell, Metric, RepetitionResult, Scenario
from anchor_ml.measurement.synthetic import SetupModel, random_hash
from anchor_ml.measurement.transactions import TX_COLUMNS

DEFAULT_KS = (1, 10, 100, 1000)
PARAM = "storeRecord"


class SequentialScenario(Scenario):
    key = "sequential"
    default_repetitions = 10
    # One unmeasured storeRecord before the first series.
    warmup_runs = 1
    metrics = (
        Metric("series_ms", "ms", level=REPETITION, digits=1),
        Metric("time_per_record_ms", "ms", level=REPETITION, digits=2),
        Metric("gas_per_record", "gas", level=REPETITION, digits=1),
        Metric("sign_ms", "ms", digits=2,
               note=lambda units: "includes the RPC calls before sending (gas, nonce, fees)"),
        Metric("inclusion_ms", "ms", digits=2),
        Metric("gas_used", "gas", digits=1),
    )
    raw_columns = CELL_COLUMNS + ["warmup"] + [
        c for c in TX_COLUMNS if c not in ("run_id", "warmup")]

    def __init__(self, bc, *, ks: Optional[Sequence[int]] = None,
                 model_id: Optional[int] = None, run_id: Optional[str] = None):
        super().__init__(run_id)
        self.bc = bc
        self.ks = sorted({int(k) for k in (ks or DEFAULT_KS)})
        if not self.ks or self.ks[0] < 1:
            raise ValueError("Series sizes must be positive integers")
        self.model = SetupModel(bc, self.key, self.run_id, model_id)

    @property
    def model_id(self) -> Optional[int]:
        return self.model.model_id

    def cells(self) -> List[Cell]:
        return [Cell(PARAM, k) for k in self.ks]

    def planned_calls(self, repetitions: int) -> List[PlannedCall]:
        store = self.bc.store_inference_call(self.model_id or 1, random_hash(), random_hash())
        planned = [PlannedCall(PARAM, store, sum(self.ks) * repetitions + self.warmup_runs)]
        return planned + self.model.planned_calls()

    def setup(self, probe: TxProbe, log: Callable[[str], None]) -> None:
        self.model.register(log)

    def _store(self, probe: TxProbe, index: int, warmup: bool = False):
        return ops.anchor_record(probe, self.model_id, random_hash(), random_hash(),
                                 op=PARAM, iteration=index, warmup=warmup)

    def warmup(self, probe: TxProbe, log: Callable[[str], None]) -> List[Tuple[Optional[Cell], Any]]:
        return [(None, self._store(probe, i, warmup=True)) for i in range(self.warmup_runs)]

    def run_repetition(self, probe: TxProbe, cell: Cell, repetition: int,
                       rng: random.Random) -> RepetitionResult:
        units = []
        started = time.perf_counter()
        for index in range(cell.k):
            units.append(self._store(probe, index))
        series_ms = (time.perf_counter() - started) * 1000
        gas_per_record = sum(u.gas_used for u in units) / cell.k
        per_record = series_ms / cell.k
        return RepetitionResult(
            metrics={"series_ms": series_ms, "time_per_record_ms": per_record,
                     "gas_per_record": gas_per_record},
            units=units,
            log=f"{series_ms:.0f} ms, {per_record:.2f} ms/record, gas {gas_per_record:.0f}/record",
        )


@register("sequential", "XI: series of k storeRecord through the app, one at a time")
def build(bc, options: ScenarioOptions) -> SequentialScenario:
    return SequentialScenario(bc, ks=options.ks, model_id=options.model_id,
                              run_id=options.run_id)
