"""
Scenario XI, sequential anchoring: series of ``storeRecord`` through the app.

A cell is a series of k inference records anchored one at a time, each
waiting for its receipt before the next is signed, through the app's own
write path (``BlockchainService.store_inference``, as the Inference page and
the CLI use it). Each record gets random query/answer hashes. The series is
timed with ``perf_counter`` from before the first call to after the last
receipt.

Repetition-level metrics describe the whole series (``series_ms``,
``time_per_record_ms`` = series_ms / k, ``gas_per_record`` = mean gas); the
unit rows hold every transaction's own timings and gas.

Sequential sending understates the throughput of individual anchoring (no
pipelined nonces); time results carry that caveat.
"""

from __future__ import annotations

import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from scenarios.chain import PlannedCall, TxProbe, random_hash
from scenarios.registry import ScenarioOptions, register
from scenarios.runner import CELL_COLUMNS, REPETITION, Cell, Metric, RepetitionResult, Scenario

DEFAULT_KS = (1, 10, 100, 1000)
PARAM = "storeRecord"

# Fixed-width payload pieces keep the setup registration's calldata constant.
_PARAMS_JSON = '{"benchmark":"sequential","framework":"none","task":"anchoring"}'
_DESCRIPTION = "Sequential anchoring scenario model (synthetic, fixed size)."

UNIT_COLUMNS = ["index", "tx_hash", "block_number", "gas_used",
                "total_ms", "sign_ms", "submit_ms", "mined_ms"]


class SequentialScenario(Scenario):
    key = "sequential"
    default_repetitions = 10
    # One unmeasured storeRecord before the first series.
    warmup_runs = 1
    metrics = (
        Metric("series_ms", "ms", level=REPETITION, digits=1),
        Metric("time_per_record_ms", "ms", level=REPETITION, digits=2),
        Metric("gas_per_record", "gas", level=REPETITION, digits=1),
        Metric("total_ms", "ms", digits=2),
        Metric("gas_used", "gas", digits=1),
    )
    raw_columns = CELL_COLUMNS + ["warmup"] + UNIT_COLUMNS

    def __init__(self, bc, *, ks: Optional[Sequence[int]] = None,
                 model_id: Optional[int] = None, run_id: Optional[str] = None):
        super().__init__(run_id)
        self.bc = bc
        self.ks = sorted({int(k) for k in (ks or DEFAULT_KS)})
        if not self.ks or self.ks[0] < 1:
            raise ValueError("Series sizes must be positive integers")
        self.model_id = model_id

    def cells(self) -> List[Cell]:
        return [Cell(PARAM, k) for k in self.ks]

    def planned_calls(self, repetitions: int) -> List[PlannedCall]:
        store = self.bc.store_inference_call(self.model_id or 1, random_hash(), random_hash())
        planned = [PlannedCall(PARAM, store, sum(self.ks) * repetitions + self.warmup_runs)]
        if self.model_id is None:
            planned.append(PlannedCall("registerModel", self._register_call(), 1))
        return planned

    def _register_fields(self) -> Dict[str, Any]:
        return dict(
            model_name=f"sequential-{self.run_id}",
            model_version="setup",
            model_hash=random_hash(),
            training_params=_PARAMS_JSON,
            accuracy=9000,
            model_type="benchmark",
            description=_DESCRIPTION,
        )

    def _register_call(self):
        return self.bc.register_model_call(**self._register_fields())

    def setup(self, probe: TxProbe, log: Callable[[str], None]) -> None:
        if self.model_id is not None:
            return
        log("Registering the model the records will reference...")
        result = self.bc.register_model(**self._register_fields())
        self.model_id = int(result["model_id"])
        log(f"  model id {self.model_id} (tx {result['tx_hash']})")

    def _store(self) -> Dict[str, Any]:
        return self.bc.store_inference(self.model_id, random_hash(), random_hash())

    def warmup(self, probe: TxProbe, log: Callable[[str], None]) -> List[Tuple[Optional[Cell], Any]]:
        units = []
        for i in range(self.warmup_runs):
            units.append((None, _unit(i, self._store())))
        return units

    def run_repetition(self, probe: TxProbe, cell: Cell, repetition: int,
                       rng: random.Random) -> RepetitionResult:
        sent = []
        started = time.perf_counter()
        for _ in range(cell.k):
            sent.append(self._store())
        series_ms = (time.perf_counter() - started) * 1000
        units = [_unit(i, result) for i, result in enumerate(sent)]
        gas_per_record = sum(u["gas_used"] for u in units) / cell.k
        per_record = series_ms / cell.k
        return RepetitionResult(
            metrics={"series_ms": series_ms, "time_per_record_ms": per_record,
                     "gas_per_record": gas_per_record},
            units=units,
            log=f"{series_ms:.0f} ms, {per_record:.2f} ms/record, gas {gas_per_record:.0f}/record",
        )


def _unit(index: int, result: Dict[str, Any]) -> Dict[str, Any]:
    info = result["receipt"]
    return {
        "index": index,
        "tx_hash": info.tx_hash,
        "block_number": info.block_number,
        "gas_used": info.gas_used,
        "total_ms": round(info.total_ms, 3),
        "sign_ms": round(info.sign_ms, 3),
        "submit_ms": round(info.submit_ms, 3),
        "mined_ms": round(info.mined_ms, 3),
    }


@register("sequential", "XI: series of k storeRecord through the app, one at a time")
def build(bc, options: ScenarioOptions) -> SequentialScenario:
    return SequentialScenario(bc, ks=options.ks, model_id=options.model_id,
                              run_id=options.run_id)
