"""
Testnet benchmark matrix: ``registerModel`` and ``storeRecord`` on a live chain.

Every operation is sent N times (default 50) **sequentially**: each
transaction waits for inclusion before the next is signed, so latencies are
isolated and no nonce contention distorts them. Per transaction it records:

* gas: ``gasUsed``, effective gas price, total cost (incl. the L1 data fee an
  OP Stack L2 reports in its receipt);
* time to inclusion: from ``eth_sendRawTransaction`` returning until the
  receipt is observed (polling resolution = the profile's ``receipt_poll_s``),
  plus the coarser ``block.timestamp - submit time`` (1 s resolution);
* time to ``safe`` and to ``finalized``: a background thread polls the node's
  block tags, so the run takes "send time + one finality window" instead of
  N x finality window.

Results go to CSV (raw per-tx rows, a per-run summary and a cumulative matrix
file). Summary rows carry mean +/- SD (sample SD), median, P95 (linear
interpolation, ``statistics.quantiles(method="inclusive")``), min and max, and
repeat the network description (client version, peers, block time, ...).
"""

from __future__ import annotations

import csv
import logging
import math
import secrets
import statistics
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence
from urllib.parse import urlparse

from core.config import Config
from core.networks import NetworkProfile

logger = logging.getLogger(__name__)

OPS = ("register", "store")
OP_LABELS = {"register": "registerModel", "store": "storeRecord"}
MATRIX_FILE = "testnet_matrix.csv"
# BOM so Excel shows "±" correctly; pandas/csv read it with "utf-8-sig".
CSV_ENCODING = "utf-8-sig"
WEI_PER_ETH = 10**18

# Fixed-width payload pieces keep calldata (and so gas) constant across runs.
_PARAMS_JSON = (
    '{"benchmark":"testnet-matrix","framework":"sklearn","task":"classification",'
    '"hyperparameters":{"n_estimators":100,"max_depth":8,"random_state":42}}'
)
_DESCRIPTION = "Testnet benchmark record (synthetic payload, fixed size)."


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------

def _clean(values: Iterable[Any]) -> List[float]:
    out = []
    for v in values:
        if v is None or v == "":
            continue
        f = float(v)
        if math.isfinite(f):
            out.append(f)
    return out


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Linear-interpolation percentile (same as numpy's default)."""
    data = sorted(_clean(values))
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    if p == 95:
        return statistics.quantiles(data, n=100, method="inclusive")[94]
    k = (len(data) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return data[lo] + (data[hi] - data[lo]) * (k - lo)


def summarize(values: Iterable[Any]) -> Dict[str, Optional[float]]:
    data = _clean(values)
    if not data:
        return {k: None for k in ("n", "mean", "sd", "median", "p95", "min", "max")} | {"n": 0}
    return {
        "n": len(data),
        "mean": statistics.mean(data),
        "sd": statistics.stdev(data) if len(data) > 1 else 0.0,
        "median": statistics.median(data),
        "p95": percentile(data, 95),
        "min": min(data),
        "max": max(data),
    }


def format_pm(mean: Optional[float], sd: Optional[float], digits: int) -> str:
    if mean is None:
        return ""
    return f"{mean:.{digits}f} ± {(sd or 0.0):.{digits}f}"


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
    "avg_block_time_s", "median_block_time_s", "block_sample",
    "block_gas_limit", "base_fee_gwei_start", "safe_lag_blocks",
    "finality_lag_blocks", "finality_lag_s", "finality_mode",
    "finality_semantics", "rpc_host", "account", "receipt_poll_s",
    "finality_poll_s",
]

SUMMARY_COLUMNS = (
    ["run_id", "op", "metric", "unit", "n", "mean", "sd", "mean_pm_sd",
     "median", "p95", "min", "max"]
    + [c for c in NETWORK_COLUMNS]
    + ["iterations", "warmup", "started_at", "finished_at"]
)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _utc_iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _to_int(value: Any) -> Optional[int]:
    """Receipt extras (OP Stack l1Fee, ...) may arrive as hex strings."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        return int.from_bytes(value, "big")
    if isinstance(value, str):
        return int(value, 16) if value.startswith("0x") else int(value)
    return int(value)


def _hex(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "hex") and not isinstance(value, str):
        text = value.hex()
        return text if text.startswith("0x") else "0x" + text
    return str(value)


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


def _calldata_len(fn) -> Optional[int]:
    try:
        data = fn._encode_transaction_data()
        text = data[2:] if data.startswith("0x") else data
        return len(text) // 2
    except Exception:
        return None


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

    JSON-RPC cannot report how many nodes a public network has; that number
    comes from the caller (``--network-nodes``) together with its source.
    ``rpc_peer_count`` is the peer count of the RPC node itself, which hosted
    providers often hide.
    """
    info: Dict[str, Any] = {
        "network": profile.key,
        "display_name": profile.display_name,
        "layer": profile.layer,
        "stack": profile.stack,
        "settlement": profile.settlement,
        "finality_mode": profile.finality_mode,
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

    sample = max(2, min(int(block_sample), latest_n + 1))
    stamps = []
    for n in range(latest_n - sample + 1, latest_n + 1):
        try:
            stamps.append(int(w3.eth.get_block(n)["timestamp"]))
        except Exception:
            continue
    diffs = [b - a for a, b in zip(stamps, stamps[1:])]
    if len(stamps) >= 2:
        info["avg_block_time_s"] = round((stamps[-1] - stamps[0]) / (len(stamps) - 1), 3)
        info["median_block_time_s"] = statistics.median(diffs)
    else:
        info["avg_block_time_s"] = ""
        info["median_block_time_s"] = ""
    info["block_sample"] = len(stamps)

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

class FinalityTracker:
    """Polls the ``safe`` / ``finalized`` tags and stamps tracked txs.

    A tx counts as safe/final once the tag's block number reaches the tx's
    block. At finalization the canonical block hash at that height is compared
    with the receipt's, so a reorg shows up as ``reorged=True``.
    """

    def __init__(
        self,
        w3,
        poll_s: float,
        *,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.w3 = w3
        self.poll_s = poll_s
        self.clock = clock
        self.sleep = sleep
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
        try:
            return int(self.w3.eth.get_block(tag)["number"])
        except Exception:
            if tag == "safe":
                self.safe_supported = False
            self.errors += 1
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
            if final_n is not None and final_n >= m.block_number:
                if m.safe_ms is None:
                    m.safe_ms = elapsed  # finalized implies safe
                m.finality_ms = elapsed
                try:
                    canonical = _hex(self.w3.eth.get_block(m.block_number)["hash"])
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

class InclusionTimeout(RuntimeError):
    pass


@dataclass
class MatrixConfig:
    iterations: int = 50
    ops: Sequence[str] = OPS
    warmup: int = 1
    track_finality: bool = True
    finality_timeout_s: float = 1800
    inclusion_timeout_s: float = 300
    model_id: Optional[int] = None
    network_nodes: Optional[str] = None
    network_nodes_source: Optional[str] = None
    block_sample: int = 100
    out_dir: Optional[Path] = None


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
    # Fatal stop (interrupt, inclusion timeout): partial results, not appended
    # to the cumulative matrix.
    aborted: Optional[str] = None
    # Non-fatal problem (some tx never reached finality in time).
    warning: Optional[str] = None


class TestnetMatrix:
    """Runs the matrix against a ``BlockchainService`` with a signing key."""

    def __init__(
        self,
        bc,
        profile: NetworkProfile,
        cfg: MatrixConfig,
        *,
        log: Callable[[str], None] = print,
    ):
        self.bc = bc
        self.w3 = bc.w3
        self.profile = profile
        self.cfg = cfg
        self.log = log
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.tracker = FinalityTracker(self.w3, profile.finality_poll_s)

    # -- payloads ------------------------------------------------------

    def register_fn(self, iteration: int):
        return self.bc._register_model_fn(
            model_name=f"tnbench-{self.run_id}",
            model_version=f"1.0.{iteration:04d}",
            model_hash=_random_hash(),
            dataset_hash=_random_hash(),
            training_params=_PARAMS_JSON,
            accuracy=9000,
            ipfs_cid="",
            model_type="benchmark",
            description=_DESCRIPTION,
            provenance_hash=_random_hash(),
            metadata_uri="",
        )

    def store_fn(self, model_id: int):
        return self.bc._store_inference_fn(model_id, _random_hash(), _random_hash())

    def _fn_for(self, op: str, iteration: int, model_id: Optional[int]):
        if op == "register":
            return self.register_fn(iteration)
        return self.store_fn(model_id or 1)

    # -- preflight -----------------------------------------------------

    def preflight(self) -> Dict[str, Any]:
        """Chain id, role and balance checks plus a cost estimate."""
        chain_id = int(self.w3.eth.chain_id)
        if chain_id != self.profile.chain_id:
            message = (
                f"RPC reports chain {chain_id}, profile {self.profile.key!r} "
                f"expects {self.profile.chain_id}. Check the RPC URL."
            )
            if self.profile.is_public:
                raise RuntimeError(message)
            # Dev nodes differ (Anvil 1337, `hardhat node` 31337).
            self.log(f"Warning: {message}")
        if self.bc.registry is None or self.bc.inference is None:
            raise RuntimeError(
                f"No contract addresses for {self.profile.key!r}. Deploy first: "
                f"npx hardhat run scripts/deploy.js --network {self.profile.key}"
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
        per_op = {}
        total_gas = 0
        n_tx = self.cfg.iterations + self.cfg.warmup
        for op in self.cfg.ops:
            fn = self._fn_for(op, 0, self.cfg.model_id)
            gas = int(fn.estimate_gas({"from": self.bc.address}))
            per_op[op] = gas
            total_gas += gas * n_tx
        if "store" in self.cfg.ops and self.cfg.model_id is None:
            # One extra registerModel creates the model storeRecord points at.
            total_gas += per_op.get("register") or int(
                self.register_fn(0).estimate_gas({"from": self.bc.address})
            )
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

    def _wait_receipt(self, tx_hash: str):
        from web3.exceptions import TransactionNotFound

        deadline = time.perf_counter() + self.cfg.inclusion_timeout_s
        poll = self.profile.receipt_poll_s
        while True:
            try:
                receipt = self.w3.eth.get_transaction_receipt(tx_hash)
                if receipt is not None and receipt.get("blockNumber") is not None:
                    return receipt, time.perf_counter()
            except TransactionNotFound:
                pass
            if time.perf_counter() > deadline:
                raise InclusionTimeout(
                    f"{tx_hash} not included within {self.cfg.inclusion_timeout_s:.0f}s"
                )
            time.sleep(poll)

    def measure_one(self, op: str, iteration: int, warmup: bool, model_id: Optional[int]) -> TxMeasurement:
        from core.blockchain import receipt_succeeded

        fn = self._fn_for(op, iteration, model_id)
        calldata = _calldata_len(fn)
        sent = self.bc.sign_and_submit(fn)
        m = TxMeasurement(
            run_id=self.run_id,
            network=self.profile.key,
            op=op,
            iteration=iteration,
            warmup=warmup,
            tx_hash=sent.tx_hash,
            nonce=sent.nonce,
            tx_type=sent.tx_type,
            submitted_at_utc=_utc_iso(sent.submitted_unix),
            calldata_bytes=calldata,
            gas_limit=sent.gas_limit,
            sign_ms=sent.sign_ms,
            submit_rpc_ms=sent.submit_ms,
            submitted_perf=sent.submitted_perf,
        )
        self._last = m
        receipt, seen_perf = self._wait_receipt(sent.tx_hash)
        m.inclusion_ms = (seen_perf - sent.submitted_perf) * 1000
        m.block_number = int(receipt["blockNumber"])
        m.block_hash = _hex(receipt.get("blockHash"))
        m.status = "success" if receipt_succeeded(receipt) else "reverted"
        m.gas_used = int(receipt.get("gasUsed", 0))
        price = receipt.get("effectiveGasPrice")
        m.effective_gas_price_wei = int(price) if price is not None else None
        m.execution_cost_wei = m.gas_used * (m.effective_gas_price_wei or 0)
        m.l1_fee_wei = _to_int(receipt.get("l1Fee"))
        m.l1_gas_used = _to_int(receipt.get("l1GasUsed"))
        m.cost_wei = m.execution_cost_wei + (m.l1_fee_wei or 0)
        m.cost_eth = m.cost_wei / WEI_PER_ETH
        try:
            block = self.w3.eth.get_block(m.block_number)
            m.block_timestamp = int(block["timestamp"])
            # Coarse (1 s block timestamps); may be slightly negative when the
            # block's slot started before the submit returned.
            m.inclusion_block_s = m.block_timestamp - sent.submitted_unix
        except Exception:
            pass

        if self.profile.finality_mode == "instant":
            m.safe_ms = m.inclusion_ms
            m.finality_ms = m.inclusion_ms
            m.reorged = False
        elif self.cfg.track_finality:
            self.tracker.track(m)
        return m

    def _register_setup_model(self) -> int:
        self.log("Registering the model that storeRecord will reference...")
        result = self.bc.register_model(
            model_name=f"tnbench-{self.run_id}",
            model_version="setup",
            model_hash=_random_hash(),
            training_params=_PARAMS_JSON,
            accuracy=9000,
            model_type="benchmark",
            description=_DESCRIPTION,
        )
        self.log(f"  model id {result['model_id']} (tx {result['tx_hash']})")
        return int(result["model_id"])

    def run(self) -> RunResult:
        cfg = self.cfg
        started_at = _utc_iso()
        network = describe_network(
            self.w3,
            self.profile,
            account=self.bc.address,
            rpc_url=Config.RPC_URL,
            network_nodes=cfg.network_nodes,
            network_nodes_source=cfg.network_nodes_source,
            block_sample=cfg.block_sample,
        )
        measurements: List[TxMeasurement] = []
        result = RunResult(
            run_id=self.run_id, network=network, measurements=measurements,
            summary=[], started_at=started_at,
        )
        use_tracker = cfg.track_finality and self.profile.finality_mode == "tag"
        if use_tracker:
            self.tracker.start()
        try:
            model_id = cfg.model_id
            if "store" in cfg.ops and model_id is None:
                model_id = self._register_setup_model()
            total = cfg.warmup + cfg.iterations
            for op in cfg.ops:
                self.log(f"{OP_LABELS[op]}: {cfg.warmup} warm-up + {cfg.iterations} measured")
                for i in range(total):
                    warm = i < cfg.warmup
                    m = self.measure_one(op, i - cfg.warmup if not warm else i, warm, model_id)
                    measurements.append(m)
                    tag = "warm-up" if warm else f"{i - cfg.warmup + 1}/{cfg.iterations}"
                    self.log(
                        f"  [{tag}] {m.status} block {m.block_number} gas {m.gas_used} "
                        f"inclusion {m.inclusion_ms:.0f} ms"
                    )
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
                    result.warning = (
                        f"finality timeout: {self.tracker.pending} tx not final "
                        f"after {cfg.finality_timeout_s:.0f}s (their finality "
                        f"columns stay empty)"
                    )
                    self.log(result.warning)
        except KeyboardInterrupt:
            result.aborted = "interrupted by user"
            self.log("Interrupted - writing partial results.")
        except InclusionTimeout as exc:
            result.aborted = str(exc)
            self.log(f"Aborting: {exc}")
            last = getattr(self, "_last", None)
            if last is not None and last not in measurements:
                last.status = "timeout"
                measurements.append(last)
        finally:
            if use_tracker:
                self.tracker.stop()
            result.finished_at = _utc_iso()
            result.summary = build_summary(
                measurements, network, run_id=self.run_id,
                iterations=cfg.iterations, warmup=cfg.warmup,
                started_at=started_at, finished_at=result.finished_at,
            )
            if cfg.out_dir is not None:
                write_results(result, Path(cfg.out_dir))
        return result


# ----------------------------------------------------------------------
# Summaries and CSV output
# ----------------------------------------------------------------------

def build_summary(
    measurements: Sequence[TxMeasurement],
    network: Dict[str, Any],
    *,
    run_id: str,
    iterations: int,
    warmup: int,
    started_at: str,
    finished_at: str,
) -> List[Dict[str, Any]]:
    rows = []
    ops = [op for op in OPS if any(m.op == op for m in measurements)]
    for op in ops:
        counted = [m for m in measurements if m.op == op and m.counted]
        for metric, unit, digits in SUMMARY_METRICS:
            stats = summarize(getattr(m, metric) for m in counted)
            row: Dict[str, Any] = {
                "run_id": run_id,
                "op": OP_LABELS[op],
                "metric": metric,
                "unit": unit,
                **{k: _round(v, digits) for k, v in stats.items() if k != "n"},
                "n": stats["n"],
                "mean_pm_sd": format_pm(stats["mean"], stats["sd"], digits),
                "iterations": iterations,
                "warmup": warmup,
                "started_at": started_at,
                "finished_at": finished_at,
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
    for key in ("sign_ms", "submit_rpc_ms", "inclusion_ms", "safe_ms", "finality_ms"):
        if data.get(key) is not None:
            data[key] = round(data[key], 3)
    if data.get("inclusion_block_s") is not None:
        data["inclusion_block_s"] = round(data["inclusion_block_s"], 3)
    if data.get("cost_eth") is not None:
        data["cost_eth"] = f"{data['cost_eth']:.18f}".rstrip("0").rstrip(".")
    return {k: ("" if v is None else v) for k, v in data.items()}


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding=CSV_ENCODING) as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def append_matrix(path: Path, rows: Sequence[Dict[str, Any]]) -> Path:
    """Append summary rows to the cumulative matrix CSV.

    If an older file has a different header, the rows go to a dated sibling
    instead of corrupting it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with open(path, newline="", encoding=CSV_ENCODING) as f:
            header = next(csv.reader(f), [])
        if header != list(SUMMARY_COLUMNS):
            alt = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d%H%M%S}{path.suffix}")
            logger.warning("%s has an older header; writing %s instead", path.name, alt.name)
            _write_csv(alt, SUMMARY_COLUMNS, rows)
            return alt
        with open(path, "a", newline="", encoding=CSV_ENCODING) as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
            for row in rows:
                writer.writerow(row)
        return path
    _write_csv(path, SUMMARY_COLUMNS, rows)
    return path


def write_results(result: RunResult, out_dir: Path) -> RunResult:
    stem = f"testnet_{result.network.get('network', 'unknown')}_{result.run_id}"
    result.raw_path = out_dir / f"{stem}_raw.csv"
    result.summary_path = out_dir / f"{stem}_summary.csv"
    _write_csv(result.raw_path, RAW_COLUMNS, (_raw_row(m) for m in result.measurements))
    _write_csv(result.summary_path, SUMMARY_COLUMNS, result.summary)
    if result.summary and not result.aborted:
        result.matrix_path = append_matrix(out_dir / MATRIX_FILE, result.summary)
    return result


def default_out_dir() -> Path:
    return Path(Config.BENCHMARK_RESULTS_DIR) / "testnet"
