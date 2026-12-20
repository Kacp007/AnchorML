"""Transaction plumbing shared by every write path: value helpers, the one
receipt waiter (:func:`wait_for_receipt`) and cost definition
(:func:`receipt_cost`), timings of a sent transaction, ``ContractCall`` and
decoded reverts (:class:`TransactionWouldRevert`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from web3 import Web3
from web3.exceptions import TransactionNotFound

ZERO_HASH = "0x" + "00" * 32


def to_hex(value: Any) -> str:
    """``0x``-prefixed hex text for bytes/HexBytes/str values."""
    if value is None:
        return ""
    if hasattr(value, "hex") and not isinstance(value, str):
        text = value.hex()
    else:
        text = str(value).strip()
    return text if text.startswith("0x") else "0x" + text


def to_int(value: Any) -> Optional[int]:
    """Receipt extras (OP Stack ``l1Fee``, ...) may arrive as hex strings."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        return int.from_bytes(value, "big")
    if isinstance(value, str):
        return int(value, 16) if value.startswith("0x") else int(value)
    return int(value)


def canonical_calldata(value: Any) -> str:
    """Normalise contract calldata for comparison and EIP-1193 payloads."""
    return to_hex(value).lower() or "0x"


def _get(obj: Any, key: str, default: Any = None) -> Any:
    getter = getattr(obj, "get", None)
    return getter(key, default) if callable(getter) else getattr(obj, key, default)


def receipt_succeeded(receipt: Any) -> bool:
    """True when a mined receipt has status 1.

    web3.py may expose ``status`` as an ``int`` or as ``HexBytes(b'\\x01')``.
    Comparing the latter to ``1`` is True for inequality, which used to mark
    successful MetaMask transactions as reverted.
    """
    status = _get(receipt, "status", 0)
    if isinstance(status, (bytes, bytearray)):
        return int.from_bytes(status, "big") == 1
    try:
        return int(status) == 1
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class ReceiptCost:
    """What a mined transaction cost.

    ``total_cost_wei`` is execution cost plus the L1 data fee an OP Stack L2
    reports in its receipt. Without an effective gas price the cost is
    unknown (``None``); it is never estimated from today's gas price.
    """

    gas_used: int
    effective_gas_price_wei: Optional[int]
    execution_cost_wei: Optional[int]
    l1_fee_wei: Optional[int]
    l1_gas_used: Optional[int]
    total_cost_wei: Optional[int]


def receipt_cost(receipt: Any) -> ReceiptCost:
    gas_used = to_int(_get(receipt, "gasUsed")) or 0
    price = to_int(_get(receipt, "effectiveGasPrice"))
    execution = gas_used * price if price is not None else None
    l1_fee = to_int(_get(receipt, "l1Fee"))
    total = None if execution is None else execution + (l1_fee or 0)
    return ReceiptCost(
        gas_used=gas_used,
        effective_gas_price_wei=price,
        execution_cost_wei=execution,
        l1_fee_wei=l1_fee,
        l1_gas_used=to_int(_get(receipt, "l1GasUsed")),
        total_cost_wei=total,
    )


class ReceiptTimeout(TimeoutError):
    """A transaction was not included within the timeout."""


def wait_for_receipt(
    w3,
    tx_hash: str,
    *,
    timeout_s: float,
    poll_s: float,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> Tuple[Any, float]:
    """Poll until *tx_hash* is mined; return ``(receipt, clock() when seen)``."""
    deadline = clock() + timeout_s
    while True:
        try:
            receipt = w3.eth.get_transaction_receipt(tx_hash)
            if receipt is not None and _get(receipt, "blockNumber") is not None:
                return receipt, clock()
        except TransactionNotFound:
            pass
        if clock() >= deadline:
            raise ReceiptTimeout(f"{tx_hash} not included within {timeout_s:.0f}s")
        sleep(poll_s)


@dataclass
class TxReceiptInfo:
    tx_hash: str
    block_number: int
    gas_used: int
    effective_gas_price: Optional[int]
    tx_cost_wei: Optional[int]
    l1_fee_wei: Optional[int] = None
    sign_ms: float = 0.0
    submit_ms: float = 0.0
    mined_ms: float = 0.0
    total_ms: float = 0.0

    @classmethod
    def from_receipt(cls, receipt: Any, tx_hash: str, **timings) -> "TxReceiptInfo":
        cost = receipt_cost(receipt)
        return cls(
            tx_hash=tx_hash,
            block_number=int(_get(receipt, "blockNumber")),
            gas_used=cost.gas_used,
            effective_gas_price=cost.effective_gas_price_wei,
            tx_cost_wei=cost.total_cost_wei,
            l1_fee_wei=cost.l1_fee_wei,
            **timings,
        )

    def as_dict(self) -> Dict[str, Any]:
        cost = self.tx_cost_wei
        return {
            "tx_hash": self.tx_hash,
            "block_number": self.block_number,
            "gas_used": self.gas_used,
            "effective_gas_price": self.effective_gas_price,
            "tx_cost_wei": cost,
            "tx_cost_gwei": None if cost is None else round(cost / 1e9, 6),
            "tx_cost_eth": None if cost is None else round(cost / 1e18, 12),
            "l1_fee_wei": self.l1_fee_wei,
            "sign_ms": round(self.sign_ms, 3),
            "submit_ms": round(self.submit_ms, 3),
            "mined_ms": round(self.mined_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


@dataclass
class SubmittedTx:
    """A signed transaction that has been handed to the node.

    ``*_perf`` values come from ``time.perf_counter`` (durations); the
    ``*_unix`` value is wall-clock time, comparable with block timestamps.
    """

    tx_hash: str
    nonce: int
    gas_limit: int
    tx_type: int
    started_perf: float
    signed_perf: float
    submitted_perf: float
    submitted_unix: float

    @property
    def sign_ms(self) -> float:
        return (self.signed_perf - self.started_perf) * 1000

    @property
    def submit_ms(self) -> float:
        return (self.submitted_perf - self.signed_perf) * 1000


@dataclass(frozen=True)
class ContractCall:
    """One contract function with its arguments, not yet sent."""

    contract: Any
    fn_name: str
    args: Tuple[Any, ...]

    @property
    def function(self):
        return self.contract.functions[self.fn_name](*self.args)

    @property
    def to(self) -> str:
        return self.contract.address

    @property
    def calldata(self) -> str:
        return canonical_calldata(self.contract.encode_abi(self.fn_name, args=list(self.args)))

    @property
    def calldata_size(self) -> int:
        return (len(self.calldata) - 2) // 2


class TransactionWouldRevert(RuntimeError):
    """The node refused to estimate a call: sending it would revert."""

    def __init__(self, reason: str, function: str = ""):
        self.reason = reason
        self.function = function
        prefix = f"{function} would revert" if function else "Transaction would revert"
        super().__init__(f"{prefix}: {reason}")


def _error_selectors(abis: Sequence[list]) -> Dict[bytes, Tuple[str, List[str]]]:
    out: Dict[bytes, Tuple[str, List[str]]] = {}
    for abi in abis:
        for item in abi:
            if item.get("type") != "error":
                continue
            types = [i["type"] for i in item.get("inputs", [])]
            signature = f"{item['name']}({','.join(types)})"
            out[bytes(Web3.keccak(text=signature)[:4])] = (item["name"], types)
    return out
