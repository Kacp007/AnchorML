"""One measured transaction: :class:`TxMeasurement` and its CSV row.

A measurement holds gas, cost (including the L1 data fee an OP Stack L2
reports in its receipt), time to inclusion and, once tracked, time to
``safe`` and ``finalized``, with where the safe time came from
(:class:`SafeSource`).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional, Sequence


WEI_PER_ETH = 10**18


class SafeSource(str, Enum):
    """Where a measurement's time-to-safe came from."""

    TAG = "tag"  # the node's ``safe`` tag reached the tx's block
    DERIVED = "derived_from_finalized"  # finalized first (or no safe tag): safe := final
    INSTANT = "instant"  # dev node: safe = final = inclusion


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
    # Items the app's contracts held before this transaction (models,
    # inference records, batches, audits): the chain-state size that Anvil's
    # per-block work grows with. Read once per cell visit, counted locally.
    stored_records: Optional[int] = None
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
    # Not exported: perf_counter value and Unix time when the tx was handed
    # to the node.
    submitted_perf: float = field(default=0.0, repr=False)
    submitted_unix: float = field(default=0.0, repr=False)

    @property
    def counted(self) -> bool:
        return not self.warmup and self.status == "success"


_INTERNAL = ("submitted_perf", "submitted_unix")
TX_COLUMNS = [f.name for f in fields(TxMeasurement) if f.name not in _INTERNAL]


def tx_row(m: TxMeasurement) -> Dict[str, Any]:
    """A measurement as a CSV row (timings rounded, cost without float noise)."""
    data = asdict(m)
    for key in _INTERNAL:
        data.pop(key, None)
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


def utc_iso(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")
