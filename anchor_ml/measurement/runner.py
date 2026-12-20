"""
The measurement harness: one runner for every scenario.

A **scenario** declares its **cells** (a parameter and a size ``k``), its
metrics and how to run one **repetition** of a cell. The runner does the rest:

1. describe the network (every summary row carries the description);
2. start the finality tracker on networks with ``safe``/``finalized`` tags;
3. the scenario's setup, then its warm-up (unmeasured);
4. for each repetition, every cell once, in an order shuffled by
   ``random.Random(seed)``, so drift over time (fees, node load, caches)
   spreads evenly over the cells instead of biasing whichever runs last;
5. wait for finality of the measured transactions;
6. summarise with ``core.stats``: one row per (cell, metric);
7. write the CSVs named by ``ctx.results``.

Metrics are **repetition-level** (one value per repetition, e.g. time per
record of a whole series) or **unit-level** (one value per unit inside a
repetition, e.g. per transaction). Unit-level values are read when the run
ends, after the finality wait, so a transaction's finality time is included;
a repetition-level value given as a callable is read then too.

Any exception aborts the run: partial raw, repetition and summary files are
written, the reason (redacted) goes into ``incomplete``, and the cumulative
file is left alone. A finality timeout is handled the same way, except that
every unit was measured.
"""

from __future__ import annotations

import random
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from anchor_ml.chain import ReceiptTimeout
from anchor_ml.core.context import ResultsNaming
from anchor_ml.core.csvio import append_csv, write_csv
from anchor_ml.core.networks import FinalityMode
from anchor_ml.core.stats import format_pm, summarize
from anchor_ml.measurement.environment import describe_network, NETWORK_COLUMNS
from anchor_ml.measurement.finality import FinalityTracker
from anchor_ml.measurement.preflight import PlannedCall, preflight
from anchor_ml.measurement.probe import TxProbe
from anchor_ml.measurement.transactions import tx_row, TxMeasurement, utc_iso

REPETITION = "repetition"
UNIT = "unit"

SUMMARY_COLUMNS = (
    ["run_id", "scenario", "subject", "param", "k", "level", "metric", "unit", "n",
     "mean", "sd", "mean_pm_sd", "median", "p95", "min", "max", "note"]
    + list(NETWORK_COLUMNS)
    + ["repetitions", "warmup", "seed", "started_at", "finished_at", "incomplete"]
)
# Leading columns of raw and repetition rows.
CELL_COLUMNS = ["run_id", "scenario", "subject", "param", "k", "repetition"]


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def visit_plan(seed: int, cells: Sequence["Cell"], repetitions: int):
    """Per repetition: the shuffled cell order and a seed for each visit.

    A generator, so the order of a repetition is drawn only when it starts.
    The visit seeds give each ``run_repetition`` its own ``random.Random``:
    what a scenario draws never shifts the cell order of later repetitions.
    """
    order_rng = random.Random(seed)
    for _ in range(repetitions):
        order = list(cells)
        order_rng.shuffle(order)
        yield order, [order_rng.getrandbits(64) for _ in order]


# ----------------------------------------------------------------------
# Scenario model
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Cell:
    """One combination a scenario measures: a parameter and a size."""

    param: str
    k: int = 1
    # Overrides the scenario's subject (e.g. one cell per artifact).
    subject: str = ""

    @property
    def label(self) -> str:
        text = self.param if self.k == 1 else f"{self.param} k={self.k}"
        return f"{text} [{self.subject}]" if self.subject else text


@dataclass(frozen=True)
class Metric:
    name: str
    unit: str
    level: str = UNIT
    # Decimals of mean ± SD.
    digits: int = 3
    # Text for the summary's ``note`` column, from the counted units (unit
    # level) or the repetition results (repetition level) of one cell.
    note: Optional[Callable[[Sequence[Any]], str]] = None


@dataclass
class RepetitionResult:
    # Repetition-level metric values. A value may be a zero-argument callable:
    # it is read when the run ends, after the finality wait (e.g. the
    # finality time of the repetition's transaction).
    metrics: Dict[str, Any] = field(default_factory=dict)
    # Units: TxMeasurement objects (their finality is read at the end) or
    # plain dict rows.
    units: List[Any] = field(default_factory=list)
    # Values of the scenario's repetition_columns (facts, not summarised).
    info: Dict[str, Any] = field(default_factory=dict)
    # One progress line for the console.
    log: str = ""

    def resolve(self) -> None:
        """Replace callable metric values with what they return now."""
        self.metrics = {name: (value() if callable(value) else value)
                        for name, value in self.metrics.items()}


class Scenario:
    """Base of every scenario. Subclasses set the attributes and override
    :meth:`cells` and :meth:`run_repetition`."""

    key: str = ""
    subject: str = ""
    default_repetitions: int = 30
    # Unmeasured runs before the first repetition (per cell or per scenario,
    # as the scenario defines its warm-up); reported in the summary.
    warmup_runs: int = 0
    metrics: Sequence[Metric] = ()
    # Columns of the raw CSV (unit rows); CELL_COLUMNS when empty.
    raw_columns: Sequence[str] = ()
    # Extra columns of the repetitions CSV, from RepetitionResult.info.
    repetition_columns: Sequence[str] = ()

    def __init__(self, run_id: Optional[str] = None):
        self.run_id = run_id or new_run_id()

    def cells(self) -> List[Cell]:
        raise NotImplementedError

    def planned_calls(self, repetitions: int) -> List[PlannedCall]:
        """Sample transactions and counts, for the preflight cost estimate."""
        return []

    def setup(self, probe: TxProbe, log: Callable[[str], None]) -> None:
        """Unmeasured preparation (e.g. registering the model records refer to)."""

    def warmup(self, probe: TxProbe,
               log: Callable[[str], None]) -> List[Tuple[Optional[Cell], Any]]:
        """Unmeasured runs; returns (cell, unit) pairs for the raw CSV (cell
        ``None`` for a warm-up that belongs to no cell)."""
        return []

    def run_repetition(self, probe: TxProbe, cell: Cell, repetition: int,
                       rng: random.Random) -> RepetitionResult:
        raise NotImplementedError


# ----------------------------------------------------------------------
# Run records
# ----------------------------------------------------------------------

@dataclass
class UnitRecord:
    cell: Optional[Cell]
    repetition: Optional[int]
    warmup: bool
    payload: Any

    @property
    def counted(self) -> bool:
        if self.warmup:
            return False
        if isinstance(self.payload, TxMeasurement):
            return self.payload.counted
        return True


@dataclass
class RepetitionRecord:
    cell: Cell
    repetition: int
    # Position of the cell in this repetition's shuffled order (from 0).
    position: int
    result: RepetitionResult


@dataclass
class RunResult:
    run_id: str
    scenario: str
    seed: int
    repetitions: int
    network: Dict[str, Any] = field(default_factory=dict)
    units: List[UnitRecord] = field(default_factory=list)
    records: List[RepetitionRecord] = field(default_factory=list)
    # The cell order of every repetition started.
    visit_order: List[List[Cell]] = field(default_factory=list)
    summary: List[Dict[str, Any]] = field(default_factory=list)
    raw_path: Optional[Path] = None
    repetitions_path: Optional[Path] = None
    summary_path: Optional[Path] = None
    cumulative_path: Optional[Path] = None
    started_at: str = ""
    finished_at: str = ""
    # Fatal stop (any exception, interrupt): partial results.
    aborted: Optional[str] = None
    # Every unit was measured, but some transactions never reached finality.
    finality_timeout: Optional[str] = None

    @property
    def incomplete(self) -> Optional[str]:
        """Why the run is partial; partial runs never reach the cumulative CSV."""
        return self.aborted or self.finality_timeout


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------

class Runner:
    """Runs *scenario* through a ``BlockchainService`` holding a signing key.

    The network is the service's context; file names come from *results*
    (``None``: write nothing).
    """

    def __init__(
        self,
        bc,
        scenario: Scenario,
        *,
        repetitions: Optional[int] = None,
        seed: Optional[int] = None,
        results: Optional[ResultsNaming] = None,
        log: Callable[[str], None] = print,
        track_finality: bool = True,
        finality_timeout_s: Optional[float] = None,
        inclusion_timeout_s: Optional[float] = None,
        network_nodes: Optional[str] = None,
        network_nodes_source: Optional[str] = None,
        block_sample: int = 100,
    ):
        self.bc = bc
        self.scenario = scenario
        self.profile = bc.profile
        self.repetitions = int(repetitions or scenario.default_repetitions)
        if self.repetitions < 1:
            raise ValueError("A run needs at least one repetition")
        self.seed = int(seed) if seed is not None else secrets.randbits(32)
        self.results = results
        self.log = log
        self.finality_timeout_s = finality_timeout_s or bc.ctx.tx.finality_timeout_s
        self.network_options = dict(network_nodes=network_nodes,
                                    network_nodes_source=network_nodes_source,
                                    block_sample=block_sample)
        self.use_tracker = track_finality and self.profile.finality_mode is FinalityMode.TAG
        self.tracker = FinalityTracker(bc.w3, self.profile.finality_poll_s)
        self.probe = TxProbe(
            bc, run_id=scenario.run_id,
            tracker=self.tracker if self.use_tracker else None,
            inclusion_timeout_s=inclusion_timeout_s or bc.ctx.tx.receipt_timeout_s,
        )

    @property
    def run_id(self) -> str:
        return self.scenario.run_id

    # -- before the run ------------------------------------------------

    def preflight(self) -> Dict[str, Any]:
        return preflight(self.bc, self.scenario.planned_calls(self.repetitions))

    def describe_network(self) -> Dict[str, Any]:
        return describe_network(self.bc.w3, self.profile, account=self.bc.address,
                                rpc_url=self.bc.ctx.rpc_url, **self.network_options)

    def plan(self) -> List[List[Cell]]:
        """The cell order of every repetition, as :meth:`run` will visit them."""
        return [order for order, _ in visit_plan(self.seed, self.scenario.cells(),
                                                 self.repetitions)]

    # -- the run -------------------------------------------------------

    def run(self) -> RunResult:
        scenario = self.scenario
        result = RunResult(run_id=self.run_id, scenario=scenario.key, seed=self.seed,
                           repetitions=self.repetitions, started_at=utc_iso())
        # Where the run is, for transactions an abort leaves behind.
        current: Dict[str, Any] = {"phase": "setup", "cell": None, "repetition": None,
                                   "mark": 0}
        cells = scenario.cells()
        try:
            result.network = self.describe_network()
            if self.use_tracker:
                self.tracker.start()
            scenario.setup(self.probe, self.log)

            current.update(phase="warmup", mark=len(self.probe.sent))
            if scenario.warmup_runs:
                self.log(f"Warm-up: {scenario.warmup_runs} (not measured)")
            for cell, unit in scenario.warmup(self.probe, self.log):
                result.units.append(UnitRecord(cell, None, True, unit))

            self.log(f"{self.repetitions} repetitions x {len(cells)} cells, seed {self.seed}")
            plan = visit_plan(self.seed, cells, self.repetitions)
            for repetition, (order, visit_seeds) in enumerate(plan):
                result.visit_order.append(order)
                for position, cell in enumerate(order):
                    current.update(phase="measure", cell=cell, repetition=repetition,
                                   mark=len(self.probe.sent))
                    rep = scenario.run_repetition(
                        self.probe, cell, repetition, random.Random(visit_seeds[position]))
                    result.records.append(RepetitionRecord(cell, repetition, position, rep))
                    for unit in rep.units:
                        result.units.append(UnitRecord(cell, repetition, False, unit))
                    self.log(f"  [{repetition + 1}/{self.repetitions}] {cell.label}"
                             + (f": {rep.log}" if rep.log else ""))
            current["phase"] = "finality"

            if self.use_tracker:
                self.log(f"Waiting for {self.tracker.pending} tx to reach 'finalized' "
                         f"(timeout {self.finality_timeout_s:.0f}s)...")
                done = self.tracker.wait_all(
                    self.finality_timeout_s,
                    progress=lambda left, waited: self.log(
                        f"  {left} tx not final yet ({waited:.0f}s waited)"),
                )
                if not done:
                    result.finality_timeout = (
                        f"finality timeout: {self.tracker.pending} tx not final after "
                        f"{self.finality_timeout_s:.0f}s (their finality columns stay empty)")
                    self.log(result.finality_timeout)
        except KeyboardInterrupt:
            result.aborted = "interrupted by user"
            self._keep_unfinished(result, current, None)
        except Exception as exc:  # any failure makes the run partial
            result.aborted = f"{type(exc).__name__}: {self.bc.ctx.redact(exc)}"
            self._keep_unfinished(result, current, exc)
        finally:
            if self.use_tracker:
                self.tracker.stop()
            self.probe.fill_block_timestamps()
            for record in result.records:
                record.result.resolve()
            if result.aborted:
                self.log(f"Aborting: {result.aborted} - writing partial results.")
            result.finished_at = utc_iso()
            result.summary = build_summary(scenario, cells, result)
            if self.results is not None:
                write_results(scenario, result, self.results)
        return result

    def _keep_unfinished(self, result: RunResult, current: Dict[str, Any],
                         exc: Optional[BaseException]) -> None:
        """Add transactions of the interrupted repetition (or warm-up) to the raw rows."""
        if current["phase"] not in ("warmup", "measure"):
            return
        known = {id(u.payload) for u in result.units}
        warm = current["phase"] == "warmup"
        for m in self.probe.sent[current["mark"]:]:
            if id(m) in known:
                continue
            if m is self.probe.in_flight:
                m.status = "timeout" if isinstance(exc, ReceiptTimeout) else "failed"
            result.units.append(UnitRecord(current["cell"], current["repetition"], warm, m))


# ----------------------------------------------------------------------
# Summary and CSV output
# ----------------------------------------------------------------------

def _value(unit: Any, name: str) -> Any:
    if isinstance(unit, dict):
        return unit.get(name)
    return getattr(unit, name, None)


def _round(value: Optional[float], digits: int) -> Any:
    if value is None:
        return ""
    return round(value, max(digits, 3))


def build_summary(scenario: Scenario, cells: Sequence[Cell], result: RunResult) -> List[Dict[str, Any]]:
    """One row per (cell, metric); n = 0 rows when nothing was measured."""
    rows = []
    for cell in cells:
        units = [u.payload for u in result.units if u.cell == cell and u.counted]
        reps = [r.result for r in result.records if r.cell == cell]
        for metric in scenario.metrics:
            if metric.level == REPETITION:
                values = [r.metrics.get(metric.name) for r in reps]
                note = metric.note(reps) if metric.note else ""
            else:
                values = [_value(u, metric.name) for u in units]
                note = metric.note(units) if metric.note else ""
            stats = summarize(values)
            row: Dict[str, Any] = {
                "run_id": result.run_id,
                "scenario": scenario.key,
                "subject": cell.subject or scenario.subject,
                "param": cell.param,
                "k": cell.k,
                "level": metric.level,
                "metric": metric.name,
                "unit": metric.unit,
                "n": stats["n"],
                **{k: _round(stats[k], metric.digits)
                   for k in ("mean", "sd", "median", "p95", "min", "max")},
                "mean_pm_sd": format_pm(stats["mean"], stats["sd"], metric.digits),
                "note": note,
                "repetitions": result.repetitions,
                "warmup": scenario.warmup_runs,
                "seed": result.seed,
                "started_at": result.started_at,
                "finished_at": result.finished_at,
                "incomplete": result.incomplete or "",
            }
            for col in NETWORK_COLUMNS:
                row[col] = result.network.get(col, "")
            rows.append(row)
    return rows


def _cell_fields(scenario: Scenario, run_id: str, cell: Optional[Cell],
                 repetition: Optional[int]) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "scenario": scenario.key,
        "subject": (cell.subject if cell else "") or scenario.subject,
        "param": cell.param if cell else "",
        "k": cell.k if cell else "",
        "repetition": "" if repetition is None else repetition,
    }


def raw_rows(scenario: Scenario, result: RunResult) -> List[Dict[str, Any]]:
    rows = []
    for u in result.units:
        payload = tx_row(u.payload) if isinstance(u.payload, TxMeasurement) else dict(u.payload)
        row = {**_cell_fields(scenario, result.run_id, u.cell, u.repetition),
               "warmup": u.warmup, **payload}
        rows.append({k: ("" if v is None else v) for k, v in row.items()})
    return rows


def repetition_metrics(scenario: Scenario) -> List[Metric]:
    return [m for m in scenario.metrics if m.level == REPETITION]


def repetition_rows(scenario: Scenario, result: RunResult) -> List[Dict[str, Any]]:
    rows = []
    for record in result.records:
        row = {**_cell_fields(scenario, result.run_id, record.cell, record.repetition),
               "position": record.position}
        for column in scenario.repetition_columns:
            value = record.result.info.get(column)
            row[column] = "" if value is None else value
        for metric in repetition_metrics(scenario):
            value = record.result.metrics.get(metric.name)
            row[metric.name] = "" if value is None else value
        rows.append(row)
    return rows


def write_results(scenario: Scenario, result: RunResult, results: ResultsNaming) -> RunResult:
    """Per-run raw, repetition and summary CSVs; complete runs also go to the cumulative one."""
    key = scenario.key
    raw_columns = list(scenario.raw_columns) or CELL_COLUMNS + ["warmup"]
    result.raw_path = write_csv(results.scenario_raw(key, result.run_id), raw_columns,
                                raw_rows(scenario, result))
    per_rep = repetition_metrics(scenario)
    if per_rep:
        result.repetitions_path = write_csv(
            results.scenario_repetitions(key, result.run_id),
            CELL_COLUMNS + ["position"] + list(scenario.repetition_columns)
            + [m.name for m in per_rep],
            repetition_rows(scenario, result))
    result.summary_path = write_csv(results.scenario_summary(key, result.run_id),
                                    SUMMARY_COLUMNS, result.summary)
    if result.summary and not result.incomplete:
        result.cumulative_path = append_csv(results.scenario_cumulative(key),
                                            SUMMARY_COLUMNS, result.summary)
    return result
