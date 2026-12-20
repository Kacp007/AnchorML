"""
Chain-side pieces of the measurement harness.

* :class:`TxMeasurement`: one transaction, sent and observed. Gas, cost
  (including the L1 data fee an OP Stack L2 reports in its receipt), time to
  inclusion and, once tracked, time to ``safe`` and ``finalized``.
* :class:`TxProbe`: sends a ``ContractCall`` one at a time (sign, submit,
  wait for the receipt) and fills a ``TxMeasurement``. On ``INSTANT``
  networks finality is inclusion; on ``TAG`` networks the measurement is
  handed to the :class:`FinalityTracker`.
* :class:`FinalityTracker`: a background thread polling the node's ``safe``
  and ``finalized`` tags, so a run takes "send time + one finality window"
  instead of N finality windows. Each row says where its safe time came from.
* :func:`describe_network`: the chain and RPC endpoint, for every summary row.
* :func:`preflight`: chain id, role and balance checks plus a cost estimate.

Time to inclusion runs from ``eth_sendRawTransaction`` returning until the
receipt is observed (resolution: the profile's ``receipt_poll_s``), plus the
coarser ``block.timestamp - submit time`` (1 s resolution).
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from anchor_ml.anchoring.batches import SentTransaction
from anchor_ml.chain import ContractCall, receipt_cost, receipt_succeeded, to_hex
from anchor_ml.core.networks import FinalityMode, NetworkProfile

logger = logging.getLogger(__name__)

WEI_PER_ETH = 10**18


class SafeSource(str, Enum):
    """Where a measurement's time-to-safe came from."""

    TAG = "tag"  # the node's ``safe`` tag reached the tx's block
    DERIVED = "derived_from_finalized"  # finalized first (or no safe tag): safe := final
    INSTANT = "instant"  # dev node: safe = final = inclusion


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


TX_COLUMNS = [f.name for f in fields(TxMeasurement) if f.name != "submitted_perf"]


def tx_row(m: TxMeasurement) -> Dict[str, Any]:
    """A measurement as a CSV row (timings rounded, cost without float noise)."""
    data = asdict(m)
    data.pop("submitted_perf", None)
    for key in ("sign_ms", "submit_rpc_ms", "inclusion_ms", "inclusion_block_s",
                "safe_ms", "finality_ms"):
        if data.get(key) is not None:
            data[key] = round(data[key], 3)
    if data.get("cost_eth") is not None:
        data["cost_eth"] = f"{data['cost_eth']:.18f}".rstrip("0").rstrip(".")
    return {k: ("" if v is None else v) for k, v in data.items()}


def safe_sources(units: Sequence[Any]) -> str:
    """The distinct safe-time sources of the transactions among *units*."""
    return ",".join(sorted({u.safe_source for u in units
                            if isinstance(u, TxMeasurement) and u.safe_source}))


NETWORK_COLUMNS = [
    "network", "display_name", "layer", "stack", "chain_id", "settlement",
    "client_version", "rpc_peer_count", "network_nodes", "network_nodes_source",
    "avg_block_time_s", "block_sample", "block_gas_limit", "base_fee_gwei_start",
    "safe_lag_blocks", "finality_lag_blocks", "finality_lag_s", "finality_mode",
    "finality_semantics", "rpc_host", "account", "receipt_poll_s",
    "finality_poll_s",
]


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def utc_iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def random_hash() -> str:
    """A random non-zero bytes32 as ``0x`` hex (synthetic payloads)."""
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
# Transaction probe
# ----------------------------------------------------------------------

class TxProbe:
    """Sends calls one at a time and measures each as a :class:`TxMeasurement`.

    Every transaction it sends is kept in :attr:`sent`; the one still waiting
    for its receipt is :attr:`in_flight`, so an aborted run can report it.
    """

    def __init__(
        self,
        bc,
        *,
        run_id: str,
        tracker: Optional[FinalityTracker] = None,
        inclusion_timeout_s: Optional[float] = None,
    ):
        self.bc = bc
        self.w3 = bc.w3
        self.profile: NetworkProfile = bc.profile
        self.run_id = run_id
        self.tracker = tracker
        self.inclusion_timeout_s = inclusion_timeout_s
        self.sent: List[TxMeasurement] = []
        self.in_flight: Optional[TxMeasurement] = None

    def _send(self, call: ContractCall, *, op: str, iteration: int,
              warmup: bool) -> Tuple[TxMeasurement, Any]:
        sent = self.bc.sign_and_submit(call)
        m = TxMeasurement(
            run_id=self.run_id,
            network=self.profile.key,
            op=op,
            iteration=iteration,
            warmup=warmup,
            tx_hash=sent.tx_hash,
            nonce=sent.nonce,
            tx_type=sent.tx_type,
            submitted_at_utc=utc_iso(sent.submitted_unix),
            calldata_bytes=call.calldata_size,
            gas_limit=sent.gas_limit,
            sign_ms=sent.sign_ms,
            submit_rpc_ms=sent.submit_ms,
            submitted_perf=sent.submitted_perf,
        )
        self.sent.append(m)
        self.in_flight = m
        receipt, seen_perf = self.bc.wait_for_receipt(sent.tx_hash, self.inclusion_timeout_s)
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
        elif self.tracker is not None:
            self.tracker.track(m)
        self.in_flight = None
        return m, receipt

    def measure(self, call: ContractCall, *, op: str, iteration: int = 0,
                warmup: bool = False) -> TxMeasurement:
        """Send *call*, wait for its receipt and return the measurement."""
        return self._send(call, op=op, iteration=iteration, warmup=warmup)[0]

    def sender(self, *, op: str, iteration: int = 0, warmup: bool = False):
        """A ``batches.anchor_batch`` sender measured by this probe.

        The tx hash is reported only after the receipt is seen, so the batch
        file rewrite never counts towards the inclusion time.
        """

        def send(call: ContractCall, on_submitted: Callable[[str], None]) -> SentTransaction:
            m, receipt = self._send(call, op=op, iteration=iteration, warmup=warmup)
            on_submitted(m.tx_hash)
            return SentTransaction(m.tx_hash, receipt, m)

        return send


# ----------------------------------------------------------------------
# Preflight
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class PlannedCall:
    """A sample of one kind of transaction a run will send, and how many."""

    label: str
    call: ContractCall
    count: int


def preflight(bc, planned: Sequence[PlannedCall]) -> Dict[str, Any]:
    """Chain id, role and balance checks plus a cost estimate for *planned*."""
    w3, profile = bc.w3, bc.profile
    chain_id = int(w3.eth.chain_id)
    if chain_id != profile.chain_id:
        # The deployment would be on another chain (deploy.js refuses the
        # same mismatch), so nothing could be measured.
        raise RuntimeError(
            f"RPC reports chain {chain_id}, profile {profile.key!r} "
            f"expects {profile.chain_id}. Check the RPC URL."
        )
    if not bc.has_auditor_role():
        raise RuntimeError(f"{bc.address} lacks AUDITOR_ROLE on this deployment.")

    fees = bc.fee_fields()
    max_fee = int(fees.get("maxFeePerGas") or fees.get("gasPrice"))
    base_fee = w3.eth.get_block("latest").get("baseFeePerGas")
    expected_fee = (
        int(base_fee) + int(fees.get("maxPriorityFeePerGas", 0))
        if base_fee is not None else max_fee
    )
    per_call: Dict[str, int] = {}
    total_gas = 0
    tx_count = 0
    for item in planned:
        gas = per_call.get(item.label)
        if gas is None:
            gas = per_call[item.label] = bc.estimate_gas(item.call)
        total_gas += gas * item.count
        tx_count += item.count
    balance = int(w3.eth.get_balance(bc.address))
    return {
        "chain_id": chain_id,
        "account": bc.address,
        "balance_eth": balance / WEI_PER_ETH,
        "gas_estimate": per_call,
        "tx_count": tx_count,
        "expected_cost_eth": total_gas * expected_fee / WEI_PER_ETH,
        "max_cost_eth": total_gas * max_fee / WEI_PER_ETH,
        "sufficient_balance": balance >= total_gas * max_fee,
    }


def check_inference_store(bc) -> None:
    """Refuse a deployment whose ``InferenceStore`` predates batched anchoring."""
    address = bc.deployment.inference
    deploy = f"npx hardhat run scripts/deploy.js --network {bc.profile.key}"
    code = bc.w3.eth.get_code(bc.inference.address)
    if not code or bytes(code) == b"":
        raise RuntimeError(f"No InferenceStore code at {address}. Deploy first: {deploy}")
    try:
        bc.get_batch_count()
    except Exception as exc:
        raise RuntimeError(
            f"The InferenceStore at {address} has no batch functions ({type(exc).__name__}). "
            f"Redeploy: {deploy}") from exc


# ----------------------------------------------------------------------
# Setup model
# ----------------------------------------------------------------------

class SetupModel:
    """The synthetic model a scenario's records refer to.

    Registered once per run in the scenario's setup (not measured), unless the
    operator names an existing model (``--model-id``). Within a scenario its
    fields have a fixed size, so the cost estimate's sample registration costs
    what the real one will.
    """

    def __init__(self, bc, scenario: str, run_id: str, model_id: Optional[int] = None):
        self.bc = bc
        self.scenario = scenario
        self.run_id = run_id
        self.model_id = model_id

    def _fields(self) -> Dict[str, Any]:
        return dict(
            model_name=f"{self.scenario}-{self.run_id}",
            model_version="setup",
            model_hash=random_hash(),
            training_params=(f'{{"benchmark":"{self.scenario}",'
                             f'"framework":"none","task":"anchoring"}}'),
            accuracy=9000,
            model_type="benchmark",
            description=f"{self.scenario} scenario model (synthetic, fixed size).",
        )

    def planned_calls(self) -> List[PlannedCall]:
        if self.model_id is not None:
            return []
        return [PlannedCall("registerModel", self.bc.register_model_call(**self._fields()), 1)]

    def register(self, log: Callable[[str], None]) -> int:
        """The model id, registering the model first when there is none."""
        if self.model_id is None:
            log("Registering the model the records will reference...")
            result = self.bc.register_model(**self._fields())
            self.model_id = int(result["model_id"])
            log(f"  model id {self.model_id} (tx {result['tx_hash']})")
        return self.model_id
