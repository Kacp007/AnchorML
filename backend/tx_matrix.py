"""
Transaction matrix: ``registerModel`` and ``storeRecord`` on any network.

Every operation is sent N times (default 50) **sequentially**: each
transaction waits for inclusion before the next is signed, so latencies are
isolated and no nonce contention distorts them. Per transaction it records:

* gas: ``gasUsed``, effective gas price, total cost (incl. the L1 data fee an
  OP Stack L2 reports in its receipt), via ``core.blockchain.receipt_cost``;
* time to inclusion: from ``eth_sendRawTransaction`` returning until the
  receipt is observed (polling resolution = the profile's ``receipt_poll_s``),
  plus the coarser ``block.timestamp - submit time`` (1 s resolution);
* time to ``safe`` and to ``finalized``: a background thread polls the node's
  block tags, so the run takes "send time + one finality window" instead of
  N x finality window. Each row says where its safe time came from.

Results go to CSV, named by the network context's results policy: raw
per-tx rows and a summary per run, plus a cumulative matrix per network that
only complete runs are appended to. Summary statistics come from
``core.stats`` (sample SD, linear-interpolation percentiles).
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from urllib.parse import urlparse

from core.blockchain import ReceiptTimeout, receipt_cost, receipt_succeeded, to_hex
from core.context import ResultsNaming
from core.csvio import append_csv, write_csv
from core.networks import FinalityMode, NetworkProfile
from core.stats import format_pm, summarize

logger = logging.getLogger(__name__)

WEI_PER_ETH = 10**18


class Operation(str, Enum):
    REGISTER = "register"
    STORE = "store"

    @property
    def label(self) -> str:
        return {"register": "registerModel", "store": "storeRecord"}[self.value]


class SafeSource(str, Enum):
    """Where a measurement's time-to-safe came from."""

    TAG = "tag"  # the node's ``safe`` tag reached the tx's block
    DERIVED = "derived_from_finalized"  # finalized first (or no safe tag): safe := final
    INSTANT = "instant"  # dev node: safe = final = inclusion


OPS = tuple(Operation)

# Fixed-width payload pieces keep calldata (and so gas) constant across runs.
_PARAMS_JSON = (
    '{"benchmark":"tx-matrix","framework":"sklearn","task":"classification",'
    '"hyperparameters":{"n_estimators":100,"max_depth":8,"random_state":42}}'
)
_DESCRIPTION = "Transaction matrix record (synthetic payload, fixed size)."


# ----------------------------------------------------------------------
# Data rows
# ----------------------------------------------------------------------

@dataclass
class TxMeasurement:
    run_id: str
    network: str
    op: str
    iteration: int
    warmup: bool
    tx_hash: str
    nonce: int
    tx_type: int
    status: str = "pending"
    submitted_at_utc: str = ""
    block_number: Optional[int] = None
    block_hash: str = ""
    block_timestamp: Optional[int] = None
    calldata_bytes: Optional[int] = None
    gas_limit: Optional[int] = None
    gas_used: Optional[int] = None
    effective_gas_price_wei: Optional[int] = None
    execution_cost_wei: Optional[int] = None
    l1_fee_wei: Optional[int] = None
    l1_gas_used: Optional[int] = None
    cost_wei: Optional[int] = None
    cost_eth: Optional[float] = None
    sign_ms: Optional[float] = None
    submit_rpc_ms: Optional[float] = None
    inclusion_ms: Optional[float] = None
    inclusion_block_s: Optional[float] = None
    safe_ms: Optional[float] = None
    safe_source: str = ""
    finality_ms: Optional[float] = None
    reorged: Optional[bool] = None
    # Not exported: perf_counter value when the tx was handed to the node.
    submitted_perf: float = field(default=0.0, repr=False)

    @property
    def counted(self) -> bool:
        return not self.warmup and self.status == "success"


RAW_COLUMNS = [f.name for f in fields(TxMeasurement) if f.name != "submitted_perf"]

# (metric, unit, digits for mean ± SD)
SUMMARY_METRICS = [
    ("gas_used", "gas", 1),
    ("cost_eth", "ETH", 9),
    ("inclusion_ms", "ms", 1),
    ("inclusion_block_s", "s", 2),
    ("safe_ms", "ms", 1),
    ("finality_ms", "ms", 1),
]

NETWORK_COLUMNS = [
    "network", "display_name", "layer", "stack", "chain_id", "settlement",
    "client_version", "rpc_peer_count", "network_nodes", "network_nodes_source",
    "avg_block_time_s", "block_sample", "block_gas_limit", "base_fee_gwei_start",
    "safe_lag_blocks", "finality_lag_blocks", "finality_lag_s", "finality_mode",
    "finality_semantics", "rpc_host", "account", "receipt_poll_s",
    "finality_poll_s",
]

SUMMARY_COLUMNS = (
    ["run_id", "op", "metric", "unit", "n", "mean", "sd", "mean_pm_sd",
     "median", "p95", "min", "max", "safe_source"]
    + list(NETWORK_COLUMNS)
    + ["iterations", "warmup", "started_at", "finished_at", "incomplete"]
)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _utc_iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _random_hash() -> str:
    while True:
        h = secrets.token_hex(32)
        if int(h, 16) != 0:
            return "0x" + h


def rpc_host(url: str) -> str:
    """Host of the RPC URL without path or query (provider keys live there)."""
    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        return f"{host}:{parsed.port}" if parsed.port else host
    except Exception:
        return ""


# ----------------------------------------------------------------------
# Network description
# ----------------------------------------------------------------------

def describe_network(
    w3,
    profile: NetworkProfile,
    *,
    account: str = "",
    rpc_url: str = "",
    network_nodes: Optional[str] = None,
    network_nodes_source: Optional[str] = None,
    block_sample: int = 100,
) -> Dict[str, Any]:
    """Snapshot of the chain and the RPC endpoint the run talks to.

    The block time is the average over the last *block_sample* blocks,
    computed from two headers (latest and latest - N), so a dry run stays
    cheap on a rate-limited RPC. JSON-RPC cannot report how many nodes a
    public network has; that number comes from the caller together with its
    source. ``rpc_peer_count`` is the RPC node's own peer count, which hosted
    providers often hide.
    """
    info: Dict[str, Any] = {
        "network": profile.key,
        "display_name": profile.display_name,
        "layer": profile.layer,
        "stack": profile.stack,
        "settlement": profile.settlement,
        "finality_mode": profile.finality_mode.value,
        "finality_semantics": profile.finality_semantics,
        "rpc_host": rpc_host(rpc_url),
        "account": account,
        "receipt_poll_s": profile.receipt_poll_s,
        "finality_poll_s": profile.finality_poll_s,
    }
    try:
        info["chain_id"] = int(w3.eth.chain_id)
    except Exception:
        info["chain_id"] = profile.chain_id
    try:
        info["client_version"] = w3.client_version
    except Exception as exc:
        info["client_version"] = f"n/a ({type(exc).__name__})"
    try:
        info["rpc_peer_count"] = int(w3.net.peer_count)
    except Exception:
        info["rpc_peer_count"] = "n/a (not exposed by RPC)"

    if network_nodes:
        info["network_nodes"] = network_nodes
        info["network_nodes_source"] = network_nodes_source or "user supplied"
    elif not profile.is_public:
        info["network_nodes"] = "1"
        info["network_nodes_source"] = "single local dev node"
    else:
        info["network_nodes"] = "n/a"
        info["network_nodes_source"] = "not provided (pass --network-nodes)"

    latest = w3.eth.get_block("latest")
    latest_n = int(latest["number"])
    info["block_gas_limit"] = int(latest.get("gasLimit", 0) or 0)
    base_fee = latest.get("baseFeePerGas")
    info["base_fee_gwei_start"] = round(int(base_fee) / 1e9, 6) if base_fee is not None else ""

    span = min(max(int(block_sample), 1), latest_n)
    info["avg_block_time_s"] = ""
    info["block_sample"] = 0
    if span >= 1:
        try:
            earlier = w3.eth.get_block(latest_n - span)
            elapsed = int(latest["timestamp"]) - int(earlier["timestamp"])
            info["avg_block_time_s"] = round(elapsed / span, 3)
            info["block_sample"] = span
        except Exception:
            pass

    for tag, key in (("safe", "safe_lag_blocks"), ("finalized", "finality_lag_blocks")):
        try:
            blk = w3.eth.get_block(tag)
            info[key] = latest_n - int(blk["number"])
            if tag == "finalized":
                info["finality_lag_s"] = int(latest["timestamp"]) - int(blk["timestamp"])
        except Exception:
            info[key] = "n/a"
            if tag == "finalized":
                info["finality_lag_s"] = "n/a"
    return info


# ----------------------------------------------------------------------
# Finality tracking
# ----------------------------------------------------------------------

_UNSUPPORTED_MARKERS = (
    "not supported", "unsupported", "method not found", "-32601",
    "invalid block tag", "unknown block tag", "invalid argument",
)


def _tag_unsupported(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _UNSUPPORTED_MARKERS)


class FinalityTracker:
    """Polls the ``safe`` / ``finalized`` tags and stamps tracked txs.

    A tx counts as safe/final once the tag's block number reaches the tx's
    block. At finalization the canonical block hash at that height is compared
    with the receipt's, so a reorg shows up as ``reorged=True``.

    Only a "tag not supported" answer turns ``safe`` tracking off; other
    errors (rate limits, timeouts) are retried with backoff and the next poll
    tries again.
    """

    def __init__(
        self,
        w3,
        poll_s: float,
        *,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        retries: int = 3,
        backoff_s: float = 0.5,
    ):
        self.w3 = w3
        self.poll_s = poll_s
        self.clock = clock
        self.sleep = sleep
        self.retries = retries
        self.backoff_s = backoff_s
        self._pending: List[TxMeasurement] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.safe_supported = True
        self.errors = 0

    def track(self, m: TxMeasurement) -> None:
        with self._lock:
            self._pending.append(m)

    @property
    def pending(self) -> int:
        with self._lock:
            return sum(1 for m in self._pending if m.finality_ms is None)

    def _tag_number(self, tag: str) -> Optional[int]:
        for attempt in range(self.retries):
            try:
                return int(self.w3.eth.get_block(tag)["number"])
            except Exception as exc:
                self.errors += 1
                if _tag_unsupported(exc):
                    if tag == "safe":
                        self.safe_supported = False
                    return None
                if attempt + 1 < self.retries:
                    self.sleep(self.backoff_s * 2 ** attempt)
        return None

    def poll_once(self) -> None:
        with self._lock:
            todo = [m for m in self._pending if m.finality_ms is None]
        if not todo:
            return
        safe_n = self._tag_number("safe") if self.safe_supported else None
        final_n = self._tag_number("finalized")
        now = self.clock()
        for m in todo:
            if m.block_number is None:
                continue
            elapsed = (now - m.submitted_perf) * 1000
            if safe_n is not None and m.safe_ms is None and safe_n >= m.block_number:
                m.safe_ms = elapsed
                m.safe_source = SafeSource.TAG.value
            if final_n is not None and final_n >= m.block_number:
                if m.safe_ms is None:
                    m.safe_ms = elapsed  # finalized implies safe
                    m.safe_source = SafeSource.DERIVED.value
                m.finality_ms = elapsed
                try:
                    canonical = to_hex(self.w3.eth.get_block(m.block_number)["hash"])
                    m.reorged = canonical.lower() != m.block_hash.lower()
                except Exception:
                    m.reorged = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self.poll_s)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="finality", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.poll_s + 5)

    def wait_all(
        self, timeout_s: float, *, progress: Optional[Callable[[int, float], None]] = None,
        progress_every_s: float = 30.0,
    ) -> bool:
        start = self.clock()
        last = start
        while self.pending:
            now = self.clock()
            if now - start > timeout_s:
                return False
            if progress and now - last >= progress_every_s:
                progress(self.pending, now - start)
                last = now
            self.sleep(min(1.0, self.poll_s))
        return True


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------

@dataclass
class MatrixConfig:
    iterations: int = 50
    ops: Sequence[Operation] = OPS
    warmup: int = 1
    track_finality: bool = True
    finality_timeout_s: float = 1800
    inclusion_timeout_s: float = 300
    model_id: Optional[int] = None
    network_nodes: Optional[str] = None
    network_nodes_source: Optional[str] = None
    block_sample: int = 100


@dataclass
class RunResult:
    run_id: str
    network: Dict[str, Any]
    measurements: List[TxMeasurement]
    summary: List[Dict[str, Any]]
    raw_path: Optional[Path] = None
    summary_path: Optional[Path] = None
    matrix_path: Optional[Path] = None
    started_at: str = ""
    finished_at: str = ""
    # Fatal stop (any exception, interrupt): partial results.
    aborted: Optional[str] = None
    # Every tx was measured, but some never reached finality in time.
    finality_timeout: Optional[str] = None

    @property
    def incomplete(self) -> Optional[str]:
        """Why the run is partial; partial runs never reach the cumulative CSV."""
        return self.aborted or self.finality_timeout


class TxMatrix:
    """Runs the matrix through a ``BlockchainService`` holding a signing key.

    The network (profile, RPC, deployment) is the service's context; output
    file names come from *results* (``None``: write nothing).
    """

    def __init__(
        self,
        bc,
        cfg: MatrixConfig,
        *,
        results: Optional[ResultsNaming] = None,
        log: Callable[[str], None] = print,
    ):
        self.bc = bc
        self.w3 = bc.w3
        self.profile: NetworkProfile = bc.profile
        self.cfg = cfg
        self.results = results
        self.log = log
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.tracker = FinalityTracker(self.w3, self.profile.finality_poll_s)
        self._in_flight: Optional[TxMeasurement] = None

    # -- payloads ------------------------------------------------------

    def register_call(self, iteration: int, warmup: bool = False):
        # Warm-up and measured transactions get distinct versions, so every
        # model the run registers is identifiable on-chain.
        suffix = "-warmup" if warmup else ""
        return self.bc.register_model_call(
            model_name=f"txmatrix-{self.run_id}",
            model_version=f"1.0.{iteration:04d}{suffix}",
            model_hash=_random_hash(),
            dataset_hash=_random_hash(),
            training_params=_PARAMS_JSON,
            accuracy=9000,
            model_type="benchmark",
            description=_DESCRIPTION,
            provenance_hash=_random_hash(),
        )

    def store_call(self, model_id: int):
        return self.bc.store_inference_call(model_id, _random_hash(), _random_hash())

    def _call_for(self, op: Operation, iteration: int, model_id: Optional[int],
                  warmup: bool = False):
        if op is Operation.REGISTER:
            return self.register_call(iteration, warmup)
        return self.store_call(model_id or 1)

    # -- preflight -----------------------------------------------------

    def preflight(self) -> Dict[str, Any]:
        """Chain id, role and balance checks plus a cost estimate."""
        chain_id = int(self.w3.eth.chain_id)
        if chain_id != self.profile.chain_id:
            # The deployment would be on another chain (deploy.js refuses
            # the same mismatch), so nothing could be measured.
            raise RuntimeError(
                f"RPC reports chain {chain_id}, profile {self.profile.key!r} "
                f"expects {self.profile.chain_id}. Check the RPC URL."
            )
        if not self.bc.has_auditor_role():
            raise RuntimeError(f"{self.bc.address} lacks AUDITOR_ROLE on this deployment.")

        fees = self.bc.fee_fields()
        max_fee = int(fees.get("maxFeePerGas") or fees.get("gasPrice"))
        base_fee = self.w3.eth.get_block("latest").get("baseFeePerGas")
        expected_fee = (
            int(base_fee) + int(fees.get("maxPriorityFeePerGas", 0))
            if base_fee is not None else max_fee
        )
        per_op: Dict[str, int] = {}
        total_gas = 0
        n_tx = self.cfg.iterations + self.cfg.warmup
        for op in self.cfg.ops:
            gas = self.bc.estimate_gas(self._call_for(op, 0, self.cfg.model_id))
            per_op[op.value] = gas
            total_gas += gas * n_tx
        if Operation.STORE in self.cfg.ops and self.cfg.model_id is None:
            # One extra registerModel creates the model storeRecord points at.
            total_gas += per_op.get(Operation.REGISTER.value) or self.bc.estimate_gas(
                self.register_call(0))
        balance = int(self.w3.eth.get_balance(self.bc.address))
        return {
            "chain_id": chain_id,
            "account": self.bc.address,
            "balance_eth": balance / WEI_PER_ETH,
            "gas_estimate_per_op": per_op,
            "tx_count": n_tx * len(self.cfg.ops),
            "expected_cost_eth": total_gas * expected_fee / WEI_PER_ETH,
            "max_cost_eth": total_gas * max_fee / WEI_PER_ETH,
            "sufficient_balance": balance >= total_gas * max_fee,
        }

    # -- measurement ---------------------------------------------------

    def measure_one(self, op: Operation, iteration: int, warmup: bool,
                    model_id: Optional[int]) -> TxMeasurement:
        call = self._call_for(op, iteration, model_id, warmup)
        sent = self.bc.sign_and_submit(call)
        m = TxMeasurement(
            run_id=self.run_id,
            network=self.profile.key,
            op=op.value,
            iteration=iteration,
            warmup=warmup,
            tx_hash=sent.tx_hash,
            nonce=sent.nonce,
            tx_type=sent.tx_type,
            submitted_at_utc=_utc_iso(sent.submitted_unix),
            calldata_bytes=call.calldata_size,
            gas_limit=sent.gas_limit,
            sign_ms=sent.sign_ms,
            submit_rpc_ms=sent.submit_ms,
            submitted_perf=sent.submitted_perf,
        )
        self._in_flight = m
        receipt, seen_perf = self.bc.wait_for_receipt(sent.tx_hash, self.cfg.inclusion_timeout_s)
        m.inclusion_ms = (seen_perf - sent.submitted_perf) * 1000
        m.block_number = int(receipt["blockNumber"])
        m.block_hash = to_hex(receipt.get("blockHash"))
        m.status = "success" if receipt_succeeded(receipt) else "reverted"
        cost = receipt_cost(receipt)
        m.gas_used = cost.gas_used
        m.effective_gas_price_wei = cost.effective_gas_price_wei
        m.execution_cost_wei = cost.execution_cost_wei
        m.l1_fee_wei = cost.l1_fee_wei
        m.l1_gas_used = cost.l1_gas_used
        m.cost_wei = cost.total_cost_wei
        m.cost_eth = None if cost.total_cost_wei is None else cost.total_cost_wei / WEI_PER_ETH
        try:
            block = self.w3.eth.get_block(m.block_number)
            m.block_timestamp = int(block["timestamp"])
            # Coarse (1 s block timestamps); may be slightly negative when the
            # block's slot started before the submit returned.
            m.inclusion_block_s = m.block_timestamp - sent.submitted_unix
        except Exception:
            pass

        if self.profile.finality_mode is FinalityMode.INSTANT:
            m.safe_ms = m.inclusion_ms
            m.finality_ms = m.inclusion_ms
            m.safe_source = SafeSource.INSTANT.value
            m.reorged = False
        elif self.cfg.track_finality:
            self.tracker.track(m)
        self._in_flight = None
        return m

    def _register_setup_model(self) -> int:
        self.log("Registering the model that storeRecord will reference...")
        result = self.bc.register_model(
            model_name=f"txmatrix-{self.run_id}",
            model_version="setup",
            model_hash=_random_hash(),
            training_params=_PARAMS_JSON,
            accuracy=9000,
            model_type="benchmark",
            description=_DESCRIPTION,
        )
        self.log(f"  model id {result['model_id']} (tx {result['tx_hash']})")
        return int(result["model_id"])

    def _measure_all(self, measurements: List[TxMeasurement]) -> None:
        cfg = self.cfg
        model_id = cfg.model_id
        if Operation.STORE in cfg.ops and model_id is None:
            model_id = self._register_setup_model()
        total = cfg.warmup + cfg.iterations
        for op in cfg.ops:
            self.log(f"{op.label}: {cfg.warmup} warm-up + {cfg.iterations} measured")
            for i in range(total):
                warm = i < cfg.warmup
                m = self.measure_one(op, i if warm else i - cfg.warmup, warm, model_id)
                measurements.append(m)
                tag = "warm-up" if warm else f"{i - cfg.warmup + 1}/{cfg.iterations}"
                self.log(
                    f"  [{tag}] {m.status} block {m.block_number} gas {m.gas_used} "
                    f"inclusion {m.inclusion_ms:.0f} ms"
                )

    def run(self) -> RunResult:
        cfg = self.cfg
        started_at = _utc_iso()
        measurements: List[TxMeasurement] = []
        result = RunResult(
            run_id=self.run_id, network={}, measurements=measurements,
            summary=[], started_at=started_at,
        )
        use_tracker = cfg.track_finality and self.profile.finality_mode is FinalityMode.TAG
        try:
            result.network = describe_network(
                self.w3,
                self.profile,
                account=self.bc.address,
                rpc_url=self.bc.ctx.rpc_url,
                network_nodes=cfg.network_nodes,
                network_nodes_source=cfg.network_nodes_source,
                block_sample=cfg.block_sample,
            )
            if use_tracker:
                self.tracker.start()
            self._measure_all(measurements)
            if use_tracker:
                self.log(
                    f"Waiting for {self.tracker.pending} tx to reach 'finalized' "
                    f"(timeout {cfg.finality_timeout_s:.0f}s)..."
                )
                done = self.tracker.wait_all(
                    cfg.finality_timeout_s,
                    progress=lambda left, waited: self.log(
                        f"  {left} tx not final yet ({waited:.0f}s waited)"
                    ),
                )
                if not done:
                    result.finality_timeout = (
                        f"finality timeout: {self.tracker.pending} tx not final "
                        f"after {cfg.finality_timeout_s:.0f}s (their finality "
                        f"columns stay empty)"
                    )
                    self.log(result.finality_timeout)
        except KeyboardInterrupt:
            result.aborted = "interrupted by user"
        except Exception as exc:  # any failure makes the run partial
            result.aborted = f"{type(exc).__name__}: {self.bc.ctx.redact(exc)}"
            in_flight = self._in_flight
            if in_flight is not None and in_flight not in measurements:
                in_flight.status = "timeout" if isinstance(exc, ReceiptTimeout) else "failed"
                measurements.append(in_flight)
        finally:
            if use_tracker:
                self.tracker.stop()
            if result.aborted:
                self.log(f"Aborting: {result.aborted} - writing partial results.")
            result.finished_at = _utc_iso()
            result.summary = build_summary(
                measurements, result.network, ops=cfg.ops, run_id=self.run_id,
                iterations=cfg.iterations, warmup=cfg.warmup,
                started_at=started_at, finished_at=result.finished_at,
                incomplete=result.incomplete,
            )
            if self.results is not None:
                write_results(result, self.results)
        return result


# ----------------------------------------------------------------------
# Summaries and CSV output
# ----------------------------------------------------------------------

def build_summary(
    measurements: Sequence[TxMeasurement],
    network: Dict[str, Any],
    *,
    ops: Sequence[Operation] = OPS,
    run_id: str,
    iterations: int,
    warmup: int,
    started_at: str,
    finished_at: str,
    incomplete: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """One row per (operation, metric); n=0 rows when nothing was measured."""
    rows = []
    for op in ops:
        counted = [m for m in measurements if m.op == op.value and m.counted]
        sources = sorted({m.safe_source for m in counted if m.safe_source})
        for metric, unit, digits in SUMMARY_METRICS:
            stats = summarize(getattr(m, metric) for m in counted)
            row: Dict[str, Any] = {
                "run_id": run_id,
                "op": op.label,
                "metric": metric,
                "unit": unit,
                "n": stats["n"],
                **{k: _round(stats[k], digits) for k in ("mean", "sd", "median", "p95", "min", "max")},
                "mean_pm_sd": format_pm(stats["mean"], stats["sd"], digits),
                "safe_source": ",".join(sources) if metric == "safe_ms" else "",
                "iterations": iterations,
                "warmup": warmup,
                "started_at": started_at,
                "finished_at": finished_at,
                "incomplete": incomplete or "",
            }
            for col in NETWORK_COLUMNS:
                row[col] = network.get(col, "")
            rows.append(row)
    return rows


def _round(value: Optional[float], digits: int) -> Any:
    if value is None:
        return ""
    return round(value, max(digits, 3))


def _raw_row(m: TxMeasurement) -> Dict[str, Any]:
    data = asdict(m)
    data.pop("submitted_perf", None)
    for key in ("sign_ms", "submit_rpc_ms", "inclusion_ms", "inclusion_block_s",
                "safe_ms", "finality_ms"):
        if data.get(key) is not None:
            data[key] = round(data[key], 3)
    if data.get("cost_eth") is not None:
        data["cost_eth"] = f"{data['cost_eth']:.18f}".rstrip("0").rstrip(".")
    return {k: ("" if v is None else v) for k, v in data.items()}


def write_results(result: RunResult, results: ResultsNaming) -> RunResult:
    """Per-run raw + summary CSVs; complete runs also go to the cumulative one."""
    result.raw_path = write_csv(results.tx_matrix_raw(result.run_id), RAW_COLUMNS,
                                (_raw_row(m) for m in result.measurements))
    result.summary_path = write_csv(results.tx_matrix_summary(result.run_id),
                                    SUMMARY_COLUMNS, result.summary)
    if result.summary and not result.incomplete:
        result.matrix_path = append_csv(results.tx_matrix_cumulative(), SUMMARY_COLUMNS,
                                        result.summary)
    return result
