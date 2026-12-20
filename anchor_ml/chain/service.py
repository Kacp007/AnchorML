"""
Blockchain Service
Sends transactions to, and reads state from, the deployed contracts of one
network context via Web3.py.

Every write is estimated first: a call the node says would revert is refused
before anything is signed, with the decoded revert reason. There is one
receipt waiter (:func:`wait_for_receipt`) and one cost definition
(:func:`receipt_cost`), shared by the direct-send path, the browser-wallet
path and the transaction matrix.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from eth_abi import decode as abi_decode
from eth_utils import event_abi_to_log_topic
from web3 import Web3
from web3.exceptions import ContractLogicError, TransactionNotFound, Web3RPCError
from web3.logs import DISCARD

from anchor_ml.core.config import Config
from anchor_ml.core.context import NetworkContext
from anchor_ml.core.hashing import hash_to_bytes32, normalize_hash
from anchor_ml.chain.wallet import WalletIdentity

logger = logging.getLogger(__name__)

ZERO_HASH = "0x" + "00" * 32


# ----------------------------------------------------------------------
# Value helpers
# ----------------------------------------------------------------------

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


# ----------------------------------------------------------------------
# Receipts
# ----------------------------------------------------------------------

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


# ----------------------------------------------------------------------
# Calls and reverts
# ----------------------------------------------------------------------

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


@dataclass
class ChainEvents:
    """Decoded contract events, plus the block ranges that could not be read."""

    by_block: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    failed_ranges: List[Tuple[int, int]] = field(default_factory=list)


# ----------------------------------------------------------------------
# Records
# ----------------------------------------------------------------------

@dataclass
class ModelRecord:
    model_id: int
    model_name: str
    model_version: str
    model_hash: str
    dataset_hash: str
    training_params: str
    accuracy: int
    ipfs_cid: str
    owner: str
    timestamp: int
    model_type: str
    description: str
    is_active: bool
    provenance_hash: str = ""
    metadata_uri: str = ""


@dataclass
class AuditRecord:
    audit_id: int
    model_id: int
    auditor: str
    timestamp: int
    audit_type: str
    result: str
    score: int
    report_hash: str
    is_passed: bool


@dataclass
class InferenceRecord:
    record_id: int
    user: str
    input_hash: str
    output_hash: str
    timestamp: int
    model_id: int


@dataclass
class BatchRecord:
    """A batch root anchored in ``InferenceStore`` (see ``anchor_ml/anchoring/merkle.py``)."""

    batch_id: int
    submitter: str
    timestamp: int
    model_id: int
    root: str
    count: int


class BlockchainService:
    """Talks to one network's deployed contracts over JSON-RPC."""

    # Public RPC providers cap eth_getLogs ranges; stay well below the caps.
    LOG_CHUNK_BLOCKS = 500
    LOG_RETRIES = 3
    LOG_RETRY_BACKOFF_S = 0.5

    def __init__(
        self,
        *,
        context: Optional[NetworkContext] = None,
        private_key: Optional[str] = None,
        wallet: Optional[WalletIdentity] = None,
        web3: Optional[Web3] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if private_key and wallet:
            raise ValueError("Pass either private_key or wallet, not both")
        self.ctx = context or Config.CONTEXT
        self.profile = self.ctx.profile
        self._sleep = sleep
        self.w3 = web3 or Web3(
            Web3.HTTPProvider(
                self.ctx.rpc_url,
                request_kwargs={"timeout": self.ctx.tx.rpc_request_timeout_s},
            )
        )
        self.wallet = wallet
        self._last_receipt = None
        self._role_ids: Dict[str, bytes] = {}
        if wallet is not None:
            # A browser wallet can build transactions here but must sign them
            # itself; Python never sees its key.
            self._private_key = None
            self.address = Web3.to_checksum_address(wallet.address)
        else:
            self._private_key = private_key or self.ctx.signing_key.reveal()
            self.ctx.check_signing_key(self._private_key)
            if not self._private_key:
                raise ValueError("A signing key or wallet identity is required")
            self.address = self.w3.eth.account.from_key(self._private_key).address

        self.deployment = self.ctx.require_deployment()
        abis = {name: self._read_abi(name) for name in (
            "AccessRegistry", "AIModelRegistry", "ModelAudit", "InferenceStore")}
        self.access = self._contract(self.deployment.access, abis["AccessRegistry"])
        self.registry = self._contract(self.deployment.registry, abis["AIModelRegistry"])
        self.audit = self._contract(self.deployment.audit, abis["ModelAudit"])
        self.inference = self._contract(self.deployment.inference, abis["InferenceStore"])
        self._errors = _error_selectors(list(abis.values()))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _contract(self, address: str, abi: list):
        return self.w3.eth.contract(address=Web3.to_checksum_address(address), abi=abi)

    def _read_abi(self, contract_name: str) -> list:
        path = self.ctx.artifacts_dir / "contracts" / f"{contract_name}.sol" / f"{contract_name}.json"
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)["abi"]
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Missing ABI {path}. Compile the contracts first: npm run compile"
            ) from exc

    @property
    def is_connected(self) -> bool:
        return self.w3.is_connected()

    # ------------------------------------------------------------------
    # Transaction path
    # ------------------------------------------------------------------

    def _decode_custom_error(self, data: str) -> Optional[str]:
        try:
            raw = bytes.fromhex(data[2:] if data.startswith("0x") else data)
        except ValueError:
            return None
        if len(raw) < 4 or raw[:4] not in self._errors:
            return None
        name, types = self._errors[raw[:4]]
        try:
            values = abi_decode(types, raw[4:])
        except Exception:
            return name
        args = ", ".join(to_hex(v) if isinstance(v, bytes) else str(v) for v in values)
        return f"{name}({args})"

    def _revert_reason(self, exc: Exception) -> str:
        data = getattr(exc, "data", None)
        if isinstance(data, str):
            decoded = self._decode_custom_error(data)
            if decoded:
                return decoded
        message = getattr(exc, "message", None) or str(exc)
        return self.ctx.redact(message)

    def estimate_gas(self, call: ContractCall, sender: Optional[str] = None) -> int:
        """Gas the node expects *call* to use. Raises if it would revert."""
        sender = Web3.to_checksum_address(sender or self.address)
        try:
            return int(call.function.estimate_gas({"from": sender}))
        except (ContractLogicError, Web3RPCError) as exc:
            raise TransactionWouldRevert(self._revert_reason(exc), call.fn_name) from exc

    def estimate_gas_limit(self, call: ContractCall, sender: Optional[str] = None) -> int:
        return int(self.estimate_gas(call, sender) * self.ctx.tx.gas_limit_multiplier)

    def fee_fields(self) -> Dict[str, int]:
        """EIP-1559 fee fields when the chain has a base fee, else legacy."""
        try:
            base_fee = self.w3.eth.get_block("latest").get("baseFeePerGas")
        except Exception:
            base_fee = None
        if base_fee is None:
            return {"gasPrice": int(self.w3.eth.gas_price)}
        try:
            tip = int(self.w3.eth.max_priority_fee)
        except Exception:
            tip = 1_000_000_000  # 1 gwei
        # 2x base fee survives several consecutive full blocks.
        return {
            "maxPriorityFeePerGas": tip,
            "maxFeePerGas": int(base_fee) * 2 + tip,
        }

    def build_transaction(self, call: ContractCall) -> Dict[str, Any]:
        """Full transaction (nonce, fees, gas) for the server-side signer."""
        sender = self.address
        return call.function.build_transaction(
            {
                "from": sender,
                "nonce": self.w3.eth.get_transaction_count(sender, "pending"),
                "gas": self.estimate_gas_limit(call, sender),
                "chainId": self.profile.chain_id,
                **self.fee_fields(),
            }
        )

    def build_wallet_transaction(
        self, call: ContractCall, from_address: Optional[str] = None
    ) -> Dict[str, Any]:
        """Transaction for a browser wallet: revert pre-check, no nonce/fees.

        MetaMask picks nonce and fees itself, so they are not looked up here.
        The estimate still runs, so the user is never asked to sign a call
        the node already knows would revert.
        """
        sender = Web3.to_checksum_address(from_address or self.address)
        self.estimate_gas(call, sender)
        return {
            "from": sender,
            "to": call.to,
            "data": call.calldata,
            "chainId": self.profile.chain_id,
            "value": 0,
        }

    def sign_and_submit(self, call: ContractCall) -> SubmittedTx:
        """Build, sign and broadcast a contract call without waiting for it."""
        if not self._private_key:
            raise RuntimeError(
                "This wallet is externally managed. Build the transaction and "
                "ask its provider (for example MetaMask) to sign it."
            )
        t0 = time.perf_counter()
        tx = self.build_transaction(call)
        signed = self.w3.eth.account.sign_transaction(tx, self._private_key)
        t_signed = time.perf_counter()
        tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        t_submitted = time.perf_counter()
        return SubmittedTx(
            tx_hash=to_hex(tx_hash),
            nonce=int(tx["nonce"]),
            gas_limit=int(tx["gas"]),
            tx_type=2 if "maxFeePerGas" in tx else 0,
            started_perf=t0,
            signed_perf=t_signed,
            submitted_perf=t_submitted,
            submitted_unix=time.time(),
        )

    def wait_for_receipt(self, tx_hash: str, timeout_s: Optional[float] = None) -> Tuple[Any, float]:
        """This network's receipt waiter (timeout and poll interval)."""
        return wait_for_receipt(
            self.w3,
            to_hex(tx_hash),
            timeout_s=timeout_s or self.ctx.tx.receipt_timeout_s,
            poll_s=self.profile.receipt_poll_s,
            sleep=self._sleep,
        )

    def _send_tx(self, call: ContractCall) -> TxReceiptInfo:
        """Sign and send a contract call; capture gas, cost and timing."""
        sent = self.sign_and_submit(call)
        receipt, t_mined = self.wait_for_receipt(sent.tx_hash)
        self._last_receipt = receipt
        if not receipt_succeeded(receipt):
            raise RuntimeError(f"Transaction reverted: {sent.tx_hash}")
        info = TxReceiptInfo.from_receipt(
            receipt,
            sent.tx_hash,
            sign_ms=sent.sign_ms,
            submit_ms=sent.submit_ms,
            mined_ms=(t_mined - sent.submitted_perf) * 1000,
            total_ms=(t_mined - sent.started_perf) * 1000,
        )
        logger.info("TX %s mined in block %s (gas=%s)", info.tx_hash, info.block_number, info.gas_used)
        return info

    def wait_for_transaction(self, tx_hash: str, timeout: Optional[float] = None) -> TxReceiptInfo:
        """Wait for a browser-submitted transaction and retain its receipt."""
        tx_hash = to_hex(tx_hash)
        t0 = time.perf_counter()
        receipt, seen = self.wait_for_receipt(tx_hash, timeout)
        elapsed = (seen - t0) * 1000
        if not receipt_succeeded(receipt):
            raise RuntimeError(f"Transaction reverted: {tx_hash}")
        self._last_receipt = receipt
        return TxReceiptInfo.from_receipt(receipt, tx_hash, mined_ms=elapsed, total_ms=elapsed)

    def find_sent_transaction(self, tx: Dict[str, Any], *, after_block: int) -> Optional[str]:
        """Hash of a transaction matching *tx* mined strictly after *after_block*.

        Streamlit remounts the hidden wallet iframe on reruns. The iframe then
        replays ``eth_sendTransaction``; MetaMask reports the replay as failed
        (nonce already used) even though the first send already mined.

        *after_block* is the latest block when the prompt opened. Anything in
        it or before was mined before the prompt, so an identical earlier
        transaction (on Anvil, often in exactly that block) never stands in
        for the one being signed.
        Every write to our contracts emits an event, so only transactions that
        logged from the target contract are inspected.
        """
        sender = str(tx.get("from") or "").lower()
        to = str(tx.get("to") or "").lower()
        data = canonical_calldata(tx.get("data", "0x"))
        if not sender or not to or data == "0x":
            return None
        start = max(int(after_block) + 1, self.deployment.deploy_block)
        try:
            latest = int(self.w3.eth.block_number)
        except Exception:
            return None
        logs, _ = self._get_logs(start, latest, [Web3.to_checksum_address(to)])
        seen = set()
        for log in reversed(logs):
            if int(log["blockNumber"]) < start:
                continue
            tx_hash = to_hex(log["transactionHash"])
            if tx_hash in seen:
                continue
            seen.add(tx_hash)
            try:
                mined = self.w3.eth.get_transaction(tx_hash)
            except Exception:
                continue
            if (
                str(mined["from"] or "").lower() == sender
                and str(mined["to"] or "").lower() == to
                and canonical_calldata(mined.get("input") or mined.get("data") or "0x") == data
            ):
                return tx_hash
        return None

    # ------------------------------------------------------------------
    # AIModelRegistry
    # ------------------------------------------------------------------

    def register_model_call(
        self,
        model_name: str,
        model_version: str,
        model_hash: str,
        dataset_hash: str = ZERO_HASH,
        training_params: str = "{}",
        accuracy: int = 0,
        ipfs_cid: str = "",
        model_type: str = "",
        description: str = "",
        provenance_hash: str = ZERO_HASH,
        metadata_uri: str = "",
    ) -> ContractCall:
        return ContractCall(self.registry, "registerModel", (
            model_name,
            model_version,
            hash_to_bytes32(model_hash),
            hash_to_bytes32(dataset_hash),
            training_params,
            int(accuracy),
            ipfs_cid,
            model_type,
            description,
            hash_to_bytes32(provenance_hash),
            metadata_uri,
        ))

    def build_register_model_transaction(
        self, from_address: Optional[str] = None, **fields
    ) -> Dict[str, Any]:
        return self.build_wallet_transaction(self.register_model_call(**fields), from_address)

    def register_model(self, **fields) -> Dict[str, Any]:
        info = self._send_tx(self.register_model_call(**fields))
        return {"tx_hash": info.tx_hash, "model_id": self.model_id_from_last_receipt(),
                "receipt": info}

    def get_model(self, model_id: int) -> ModelRecord:
        raw = self.registry.functions.getModel(model_id).call()
        return ModelRecord(
            model_id=model_id,
            owner=raw[0],
            timestamp=raw[1],
            accuracy=raw[2],
            is_active=raw[3],
            model_hash=self._hex(raw[4]),
            dataset_hash=self._hex(raw[5]),
            model_name=raw[6],
            model_version=raw[7],
            training_params=raw[8],
            ipfs_cid=raw[9],
            model_type=raw[10],
            description=raw[11],
            provenance_hash=self._hex(raw[12]) if len(raw) > 12 else "",
            metadata_uri=raw[13] if len(raw) > 13 else "",
        )

    def get_model_count(self) -> int:
        return self.registry.functions.modelCount().call()

    def verify_model_hash(self, model_id: int, model_hash: str) -> bool:
        return self.registry.functions.verifyModelHash(
            model_id, hash_to_bytes32(model_hash)
        ).call()

    def find_model_by_hash(self, query_hash: str) -> Optional[ModelRecord]:
        """Return the first model whose model/provenance/dataset hash matches.

        There is no on-chain reverse index, so this scans every registered
        model. Returns ``None`` when nothing matches or the chain is
        unreachable.
        """
        target = normalize_hash(query_hash)
        if not target:
            return None
        try:
            count = self.get_model_count()
        except Exception:
            return None
        for mid in range(1, count + 1):
            try:
                m = self.get_model(mid)
            except Exception:
                continue
            if any(
                normalize_hash(h) == target
                for h in (m.model_hash, m.provenance_hash, m.dataset_hash)
            ):
                return m
        return None

    # ------------------------------------------------------------------
    # AccessRegistry
    # ------------------------------------------------------------------

    def _role_id(self, name: str) -> bytes:
        """Read a role constant, caching it -- role ids are immutable."""
        if name not in self._role_ids:
            self._role_ids[name] = self.access.functions[name]().call()
        return self._role_ids[name]

    def get_auditor_role(self) -> bytes:
        return self._role_id("AUDITOR_ROLE")

    def get_default_admin_role(self) -> bytes:
        return self._role_id("DEFAULT_ADMIN_ROLE")

    def has_role(self, role: bytes, address: Optional[str] = None) -> bool:
        account = Web3.to_checksum_address(address or self.address)
        return bool(self.access.functions.hasRole(role, account).call())

    def has_auditor_role(self, address: Optional[str] = None) -> bool:
        return self.has_role(self.get_auditor_role(), address)

    def has_default_admin_role(self, address: Optional[str] = None) -> bool:
        return self.has_role(self.get_default_admin_role(), address)

    def build_grant_auditor_transaction(
        self, address: str, from_address: Optional[str] = None
    ) -> Dict[str, Any]:
        """Prepare an unsigned role grant for an external wallet provider."""
        call = ContractCall(self.access, "grantRole", (
            self.get_auditor_role(), Web3.to_checksum_address(address)))
        return self.build_wallet_transaction(call, from_address)

    def build_revoke_auditor_transaction(
        self, address: str, from_address: Optional[str] = None
    ) -> Dict[str, Any]:
        """Prepare an unsigned role revocation for an external wallet provider."""
        call = ContractCall(self.access, "revokeRole", (
            self.get_auditor_role(), Web3.to_checksum_address(address)))
        return self.build_wallet_transaction(call, from_address)

    # ------------------------------------------------------------------
    # ModelAudit
    # ------------------------------------------------------------------

    def record_audit_call(
        self,
        model_id: int,
        audit_type: str,
        result: str,
        score: int,
        report_hash: str,
        is_passed: bool,
    ) -> ContractCall:
        return ContractCall(self.audit, "recordAudit", (
            int(model_id), audit_type, result, int(score),
            hash_to_bytes32(report_hash), bool(is_passed),
        ))

    def build_record_audit_transaction(
        self, from_address: Optional[str] = None, **fields
    ) -> Dict[str, Any]:
        """Prepare an unsigned audit transaction for MetaMask or another wallet."""
        return self.build_wallet_transaction(self.record_audit_call(**fields), from_address)

    def record_audit(self, **fields) -> Dict[str, Any]:
        info = self._send_tx(self.record_audit_call(**fields))
        return {"tx_hash": info.tx_hash, "audit_id": self.audit_id_from_last_receipt(),
                "receipt": info}

    def get_audit(self, audit_id: int) -> AuditRecord:
        raw = self.audit.functions.getAudit(audit_id).call()
        return AuditRecord(
            audit_id=audit_id,
            auditor=raw[0],
            timestamp=raw[1],
            score=raw[2],
            is_passed=raw[3],
            model_id=raw[4],
            report_hash=self._hex(raw[5]),
            audit_type=raw[6],
            result=raw[7],
        )

    def get_audit_count(self) -> int:
        return self.audit.functions.auditCount().call()

    def get_audits_by_model(self, model_id: int) -> List[int]:
        return self.audit.functions.getAuditsByModel(model_id).call()

    # ------------------------------------------------------------------
    # InferenceStore
    # ------------------------------------------------------------------

    def store_inference_call(self, model_id: int, input_hash: str, output_hash: str) -> ContractCall:
        return ContractCall(self.inference, "storeRecord", (
            int(model_id), hash_to_bytes32(input_hash), hash_to_bytes32(output_hash)))

    def build_store_inference_transaction(
        self,
        model_id: int,
        input_hash: str,
        output_hash: str,
        from_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.build_wallet_transaction(
            self.store_inference_call(model_id, input_hash, output_hash), from_address)

    def store_inference(self, model_id: int, input_hash: str, output_hash: str) -> Dict[str, Any]:
        info = self._send_tx(self.store_inference_call(model_id, input_hash, output_hash))
        return {"tx_hash": info.tx_hash, "record_id": self.record_id_from_last_receipt(),
                "receipt": info}

    def model_id_from_last_receipt(self) -> int:
        return self._event_id(self.registry, "ModelRegistered", "modelId", "modelCount")

    def audit_id_from_last_receipt(self) -> int:
        return self._event_id(self.audit, "AuditRecorded", "auditId", "auditCount")

    def record_id_from_last_receipt(self) -> int:
        return self._event_id(self.inference, "RecordStored", "recordId", "recordCount")

    def get_inference(self, record_id: int) -> InferenceRecord:
        raw = self.inference.functions.getRecord(record_id).call()
        return InferenceRecord(
            record_id=record_id,
            user=raw[0],
            timestamp=raw[1],
            model_id=raw[2],
            input_hash=self._hex(raw[3]),
            output_hash=self._hex(raw[4]),
        )

    def get_inference_count(self) -> int:
        return self.inference.functions.recordCount().call()

    def verify_inference(self, record_id: int, input_hash: str, output_hash: str) -> bool:
        return self.inference.functions.verifyRecord(
            record_id, hash_to_bytes32(input_hash), hash_to_bytes32(output_hash),
        ).call()

    # -- batched anchoring ---------------------------------------------

    def store_batch_root_call(self, root: str, count: int, model_id: int) -> ContractCall:
        return ContractCall(self.inference, "storeBatchRoot", (
            hash_to_bytes32(root), int(count), int(model_id)))

    def build_store_batch_root_transaction(
        self, root: str, count: int, model_id: int, from_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.build_wallet_transaction(
            self.store_batch_root_call(root, count, model_id), from_address)

    def store_batch_root(self, root: str, count: int, model_id: int) -> Dict[str, Any]:
        info = self._send_tx(self.store_batch_root_call(root, count, model_id))
        return {"tx_hash": info.tx_hash, "batch_id": self.batch_id_from_last_receipt(),
                "receipt": info}

    def batch_id_from_last_receipt(self) -> int:
        return self.batch_id_from_receipt(self._last_receipt)

    def batch_id_from_receipt(self, receipt: Any) -> int:
        """The batch id a ``storeBatchRoot`` receipt reports (sent via ``sign_and_submit``)."""
        return self._event_id(self.inference, "BatchRootStored", "batchId", "batchCount",
                              receipt=receipt)

    def get_batch(self, batch_id: int) -> BatchRecord:
        raw = self.inference.functions.getBatch(batch_id).call()
        return BatchRecord(
            batch_id=batch_id,
            submitter=raw[0],
            timestamp=raw[1],
            model_id=raw[2],
            root=self._hex(raw[3]),
            count=raw[4],
        )

    def get_batch_count(self) -> int:
        return self.inference.functions.batchCount().call()

    def verify_batch_record_call(
        self, batch_id: int, index: int, input_hash: str, output_hash: str,
        proof: Sequence[str],
    ) -> ContractCall:
        """The on-chain proof check as a call: ``eth_call`` it, or estimate its gas."""
        return ContractCall(self.inference, "verifyBatchRecord", (
            int(batch_id), int(index), hash_to_bytes32(input_hash),
            hash_to_bytes32(output_hash), [hash_to_bytes32(h) for h in proof]))

    def verify_batch_record(
        self, batch_id: int, index: int, input_hash: str, output_hash: str,
        proof: Sequence[str],
    ) -> bool:
        """Whether the contract accepts this record's inclusion proof (no gas)."""
        call = self.verify_batch_record_call(batch_id, index, input_hash, output_hash, proof)
        return bool(call.function.call())

    # ------------------------------------------------------------------
    # Chain inspection (used by the ledger visualisation)
    # ------------------------------------------------------------------

    def get_block(self, block_identifier, full_transactions: bool = False) -> Dict[str, Any]:
        return dict(self.w3.eth.get_block(block_identifier, full_transactions=full_transactions))

    def get_latest_block_number(self) -> int:
        return self.w3.eth.block_number

    def _get_logs(
        self, start: int, end: int, addresses: List[str]
    ) -> Tuple[List[Any], List[Tuple[int, int]]]:
        """``eth_getLogs`` in chunks, each retried with backoff.

        Returns the logs plus the ranges that still failed after retries.
        """
        logs: List[Any] = []
        failed: List[Tuple[int, int]] = []
        for chunk_from in range(start, end + 1, self.LOG_CHUNK_BLOCKS):
            chunk_to = min(chunk_from + self.LOG_CHUNK_BLOCKS - 1, end)
            params = {"fromBlock": chunk_from, "toBlock": chunk_to, "address": addresses}
            for attempt in range(self.LOG_RETRIES):
                try:
                    logs.extend(self.w3.eth.get_logs(params))
                    break
                except Exception as exc:
                    if attempt + 1 == self.LOG_RETRIES:
                        logger.warning(
                            "eth_getLogs %s-%s failed after %s attempts: %s",
                            chunk_from, chunk_to, self.LOG_RETRIES, self.ctx.redact(exc),
                        )
                        failed.append((chunk_from, chunk_to))
                    else:
                        self._sleep(self.LOG_RETRY_BACKOFF_S * 2 ** attempt)
        return logs, failed

    def collect_chain_events(self, from_block: int, to_block: int) -> ChainEvents:
        """Decode our contracts' events across a block range.

        Each descriptor in ``by_block[n]`` has a ``kind`` ("model" /
        "inference" / "batch" / "audit"), a short label, the tx hash and the decoded
        args. Nothing below the deployment block is queried.
        """
        decoders = {}
        for kind, contract, name, describe in (
            ("model", self.registry, "ModelRegistered", self._describe_model),
            ("inference", self.inference, "RecordStored", self._describe_inference),
            ("batch", self.inference, "BatchRootStored", self._describe_batch),
            ("audit", self.audit, "AuditRecorded", self._describe_audit),
        ):
            event = contract.events[name]()
            topic = bytes(event_abi_to_log_topic(event.abi))
            decoders[(contract.address.lower(), topic)] = (kind, event, describe)

        start = max(int(from_block), self.deployment.deploy_block, 0)
        result = ChainEvents()
        if start > to_block:
            return result
        addresses = sorted({address for address, _ in decoders}, key=str)
        logs, result.failed_ranges = self._get_logs(
            start, int(to_block), [Web3.to_checksum_address(a) for a in addresses])

        entries = []
        for log in logs:
            topics = log.get("topics") or []
            if not topics:
                continue
            key = (str(log["address"]).lower(), bytes(topics[0]))
            if key not in decoders:
                continue
            kind, event, describe = decoders[key]
            try:
                decoded = event.process_log(log)
            except Exception:
                continue
            args = dict(decoded["args"])
            entries.append((
                int(log["blockNumber"]),
                int(log.get("transactionIndex", 0) or 0),
                int(log.get("logIndex", 0) or 0),
                {
                    "kind": kind,
                    "label": describe(args),
                    "tx_hash": to_hex(log["transactionHash"]),
                    "args": {k: self._jsonable(v) for k, v in args.items()},
                },
            ))
        entries.sort(key=lambda e: (e[0], e[1], e[2]))
        for block_num, _, _, descriptor in entries:
            result.by_block.setdefault(block_num, []).append(descriptor)
        return result

    @staticmethod
    def _describe_model(args) -> str:
        return f"Model #{args['modelId']} registered: {args.get('modelName', '')}"

    @staticmethod
    def _describe_inference(args) -> str:
        return f"Inference #{args['recordId']} stored (model {args.get('modelId', '?')})"

    @staticmethod
    def _describe_batch(args) -> str:
        return (f"Batch #{args['batchId']} anchored: {args.get('count', '?')} records "
                f"(model {args.get('modelId', '?')})")

    @staticmethod
    def _describe_audit(args) -> str:
        return f"Audit #{args['auditId']} recorded ({args.get('auditType', '')})"

    @staticmethod
    def _jsonable(value):
        if isinstance(value, (bytes, bytearray)):
            return "0x" + value.hex()
        return value

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _event_id(self, contract, event_name: str, arg_name: str, fallback_counter: str,
                  receipt: Any = None) -> int:
        """Resolve a new record id from a mined receipt's event log.

        The receipt defaults to the last one this service waited for. Falls
        back to reading the on-chain counter if the log cannot be decoded
        (keeps behaviour robust across ABI variations).
        """
        if receipt is None:
            receipt = self._last_receipt
        if receipt is not None:
            try:
                logs = contract.events[event_name]().process_receipt(receipt, errors=DISCARD)
                if logs:
                    return int(logs[0]["args"][arg_name])
            except Exception:
                logger.debug("Could not decode %s event; using counter", event_name)
        return int(contract.functions[fallback_counter]().call())

    @staticmethod
    def _hex(value) -> str:
        return value.hex() if isinstance(value, (bytes, bytearray)) else value
