"""
Blockchain Service
Sends real transactions and reads state from the deployed smart contracts
via Web3.py.
"""

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from web3 import Web3
from web3.logs import DISCARD

from core.config import Config
from core.hashing import hash_to_bytes32, normalize_hash
from core.wallet import WalletIdentity

logger = logging.getLogger(__name__)


def canonical_calldata(value: Any) -> str:
    """Normalise contract calldata for comparison and EIP-1193 payloads."""
    if value is None:
        return "0x"
    if isinstance(value, (bytes, bytearray)):
        return "0x" + bytes(value).hex()
    text = str(value).strip().lower()
    return text if text.startswith("0x") else "0x" + text


def receipt_succeeded(receipt: Any) -> bool:
    """True when a mined receipt has status 1.

    web3.py may expose ``status`` as an ``int`` or as ``HexBytes(b'\\x01')``.
    Comparing the latter to ``1`` is True for inequality, which used to mark
    successful MetaMask transactions as reverted.
    """
    getter = getattr(receipt, "get", None)
    status = getter("status", 0) if callable(getter) else getattr(receipt, "status", 0)
    if isinstance(status, (bytes, bytearray)):
        return int.from_bytes(status, "big") == 1
    try:
        return int(status) == 1
    except (TypeError, ValueError):
        return False


def _tx_hash_hex(value: Any) -> str:
    if hasattr(value, "hex") and not isinstance(value, str):
        text = value.hex()
    else:
        text = str(value).strip()
    if text.startswith("0x"):
        return text
    return "0x" + text


@dataclass
class TxReceiptInfo:
    tx_hash: str
    block_number: int
    gas_used: int
    effective_gas_price: int
    tx_cost_wei: int
    sign_ms: float = 0.0
    submit_ms: float = 0.0
    mined_ms: float = 0.0
    total_ms: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "tx_hash": self.tx_hash,
            "block_number": self.block_number,
            "gas_used": self.gas_used,
            "effective_gas_price": self.effective_gas_price,
            "tx_cost_wei": self.tx_cost_wei,
            "tx_cost_gwei": round(self.tx_cost_wei / 1e9, 6),
            "tx_cost_eth": round(self.tx_cost_wei / 1e18, 12),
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


class BlockchainService:
    """Talks to the deployed contracts over JSON-RPC."""

    # Public RPC providers cap eth_getLogs ranges; stay well below the caps.
    LOG_CHUNK_BLOCKS = 500

    def __init__(
        self,
        rpc_url: Optional[str] = None,
        private_key: Optional[str] = None,
        wallet: Optional[WalletIdentity] = None,
    ):
        if private_key and wallet:
            raise ValueError("Pass either private_key or wallet, not both")

        self.w3 = Web3(
            Web3.HTTPProvider(
                rpc_url or Config.RPC_URL,
                request_kwargs={"timeout": Config.RPC_REQUEST_TIMEOUT},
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
            self._private_key = private_key or Config.PRIVATE_KEY
            Config.validate_signing_key(self._private_key)
            if not self._private_key:
                raise ValueError("A signing key or wallet identity is required")
            self.address = self.w3.eth.account.from_key(self._private_key).address

        self.access = self._load_contract("AccessRegistry", Config.ACCESS_ADDRESS)
        self.registry = self._load_contract(
            "AIModelRegistry", Config.REGISTRY_ADDRESS
        )
        self.audit = self._load_contract("ModelAudit", Config.AUDIT_ADDRESS)
        self.inference = self._load_contract(
            "InferenceStore", Config.INFERENCE_ADDRESS
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_contract(self, name: str, address: str):
        if not address:
            logger.warning("No address configured for %s", name)
            return None
        abi = self._read_abi(name)
        return self.w3.eth.contract(
            address=Web3.to_checksum_address(address), abi=abi
        )

    def _read_abi(self, contract_name: str) -> list:
        import json

        artifact_path = (
            Config.ARTIFACTS_DIR
            / "contracts"
            / f"{contract_name}.sol"
            / f"{contract_name}.json"
        )
        with open(artifact_path) as f:
            return json.load(f)["abi"]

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

    def estimate_gas_limit(self, fn, sender: str) -> int:
        try:
            estimate = fn.estimate_gas({"from": sender})
        except Exception as exc:
            logger.debug("Gas estimation failed (%s); using 3M fallback", exc)
            return 3_000_000
        return int(estimate * Config.GAS_LIMIT_MULTIPLIER)

    def build_transaction(
        self, fn, from_address: Optional[str] = None
    ) -> Dict[str, Any]:
        """Build a contract transaction for a local or future external signer."""
        sender = Web3.to_checksum_address(from_address or self.address)
        return fn.build_transaction(
            {
                "from": sender,
                "nonce": self.w3.eth.get_transaction_count(sender, "pending"),
                "gas": self.estimate_gas_limit(fn, sender),
                "chainId": self.w3.eth.chain_id,
                **self.fee_fields(),
            }
        )

    def sign_and_submit(self, fn) -> SubmittedTx:
        """Build, sign and broadcast a contract call without waiting for it."""
        if not self._private_key:
            raise RuntimeError(
                "This wallet is externally managed. Build the transaction and "
                "ask its provider (for example MetaMask) to sign it."
            )
        t0 = time.perf_counter()
        tx = self.build_transaction(fn)
        signed = self.w3.eth.account.sign_transaction(tx, self._private_key)
        t_signed = time.perf_counter()
        tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        t_submitted = time.perf_counter()
        submitted_unix = time.time()
        return SubmittedTx(
            tx_hash=_tx_hash_hex(tx_hash),
            nonce=int(tx["nonce"]),
            gas_limit=int(tx["gas"]),
            tx_type=2 if "maxFeePerGas" in tx else 0,
            started_perf=t0,
            signed_perf=t_signed,
            submitted_perf=t_submitted,
            submitted_unix=submitted_unix,
        )

    def _receipt_info(self, receipt, tx_hash: str, **timings) -> TxReceiptInfo:
        effective_gas_price = receipt.get("effectiveGasPrice") or self.w3.eth.gas_price
        gas_used = receipt.get("gasUsed", 0)
        return TxReceiptInfo(
            tx_hash=tx_hash,
            block_number=receipt.blockNumber,
            gas_used=gas_used,
            effective_gas_price=effective_gas_price,
            tx_cost_wei=gas_used * effective_gas_price,
            **timings,
        )

    def _send_tx(self, fn) -> TxReceiptInfo:
        """Build, sign and send a contract call; capture gas + timing."""
        sent = self.sign_and_submit(fn)
        receipt = self.w3.eth.wait_for_transaction_receipt(
            sent.tx_hash, timeout=Config.TX_RECEIPT_TIMEOUT
        )
        t_mined = time.perf_counter()
        self._last_receipt = receipt
        if not receipt_succeeded(receipt):
            raise RuntimeError(f"Transaction reverted: {sent.tx_hash}")

        info = self._receipt_info(
            receipt,
            sent.tx_hash,
            sign_ms=sent.sign_ms,
            submit_ms=sent.submit_ms,
            mined_ms=(t_mined - sent.submitted_perf) * 1000,
            total_ms=(t_mined - sent.started_perf) * 1000,
        )
        logger.info(
            "TX %s mined in block %s (gas=%s)",
            info.tx_hash, info.block_number, info.gas_used,
        )
        return info

    def wait_for_transaction(
        self, tx_hash: str, timeout: Optional[int] = None
    ) -> TxReceiptInfo:
        """Wait for a browser-submitted transaction and retain its receipt."""
        tx_hash = _tx_hash_hex(tx_hash)
        t0 = time.perf_counter()
        receipt = self.w3.eth.wait_for_transaction_receipt(
            tx_hash, timeout=timeout or Config.TX_RECEIPT_TIMEOUT
        )
        elapsed = (time.perf_counter() - t0) * 1000
        if not receipt_succeeded(receipt):
            raise RuntimeError(f"Transaction reverted: {tx_hash}")
        self._last_receipt = receipt
        return self._receipt_info(
            receipt, tx_hash, sign_ms=0, submit_ms=0,
            mined_ms=elapsed, total_ms=elapsed,
        )

    def _contract_addresses(self) -> List[str]:
        return [
            c.address
            for c in (self.access, self.registry, self.audit, self.inference)
            if c is not None
        ]

    def recent_block_window(self, seconds: float) -> int:
        """Number of blocks covering roughly *seconds* on this chain."""
        block_time = max(float(Config.PROFILE.nominal_block_time_s), 0.1)
        return max(16, int(seconds / block_time))

    def find_sent_transaction(
        self, tx: Dict[str, Any], *, lookback: Optional[int] = None
    ) -> Optional[str]:
        """Return the hash of a recently mined tx matching *tx*'s from/to/data.

        Streamlit remounts the hidden wallet iframe on reruns. The iframe then
        replays ``eth_sendTransaction``; MetaMask reports the replay as failed
        (nonce already used) even though the first send already mined.

        Every write to our contracts emits an event, so only transactions that
        logged from one of them are inspected. That keeps the search cheap on a
        public chain with full blocks.
        """
        sender = str(tx.get("from") or "").lower()
        to = str(tx.get("to") or "").lower()
        data = canonical_calldata(tx.get("data", "0x"))
        if not sender or not to or data == "0x":
            return None
        try:
            latest = int(self.w3.eth.block_number)
        except Exception:
            return None
        if lookback is None:
            lookback = self.recent_block_window(Config.PROFILE.recovery_lookback_s)
        start = max(0, latest - lookback, Config.DEPLOY_BLOCK)
        try:
            logs = self.w3.eth.get_logs({
                "fromBlock": start,
                "toBlock": latest,
                "address": [Web3.to_checksum_address(to)],
            })
        except Exception:
            return None
        seen = set()
        for log in reversed(list(logs)):
            tx_hash = _tx_hash_hex(log["transactionHash"])
            if tx_hash in seen:
                continue
            seen.add(tx_hash)
            try:
                mined = self.w3.eth.get_transaction(tx_hash)
                mined_from = str(mined["from"] or "").lower()
                mined_to = str(mined["to"] or "").lower()
                mined_data = canonical_calldata(
                    mined.get("input") or mined.get("data") or "0x"
                )
            except Exception:
                continue
            if mined_from == sender and mined_to == to and mined_data == data:
                return tx_hash
        return None

    @property
    def is_connected(self) -> bool:
        return self.w3.is_connected()

    # ------------------------------------------------------------------
    # AIModelRegistry
    # ------------------------------------------------------------------

    def _register_model_fn(
        self,
        model_name: str,
        model_version: str,
        model_hash: str,
        dataset_hash: str = "0x" + "00" * 32,
        training_params: str = "{}",
        accuracy: int = 0,
        ipfs_cid: str = "",
        model_type: str = "",
        description: str = "",
        provenance_hash: str = "0x" + "00" * 32,
        metadata_uri: str = "",
    ):
        return self.registry.functions.registerModel(
            model_name,
            model_version,
            self._to_bytes32(model_hash),
            self._to_bytes32(dataset_hash),
            training_params,
            accuracy,
            ipfs_cid,
            model_type,
            description,
            self._to_bytes32(provenance_hash),
            metadata_uri,
        )

    def build_register_model_transaction(
        self,
        model_name: str,
        model_version: str,
        model_hash: str,
        dataset_hash: str = "0x" + "00" * 32,
        training_params: str = "{}",
        accuracy: int = 0,
        ipfs_cid: str = "",
        model_type: str = "",
        description: str = "",
        provenance_hash: str = "0x" + "00" * 32,
        metadata_uri: str = "",
        from_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        fn = self._register_model_fn(
            model_name, model_version, model_hash, dataset_hash,
            training_params, accuracy, ipfs_cid, model_type, description,
            provenance_hash, metadata_uri,
        )
        return self.build_transaction(fn, from_address)

    def register_model(
        self,
        model_name: str,
        model_version: str,
        model_hash: str,
        dataset_hash: str = "0x" + "00" * 32,
        training_params: str = "{}",
        accuracy: int = 0,
        ipfs_cid: str = "",
        model_type: str = "",
        description: str = "",
        provenance_hash: str = "0x" + "00" * 32,
        metadata_uri: str = "",
    ) -> Dict[str, Any]:
        fn = self._register_model_fn(
            model_name, model_version, model_hash, dataset_hash,
            training_params, accuracy, ipfs_cid, model_type, description,
            provenance_hash, metadata_uri,
        )
        info = self._send_tx(fn)
        model_id = self._event_id(
            self.registry, "ModelRegistered", "modelId", "modelCount"
        )
        return {"tx_hash": info.tx_hash, "model_id": model_id, "receipt": info}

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
            model_id, self._to_bytes32(model_hash)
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
    # ModelAudit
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
        account = Web3.to_checksum_address(address)
        fn = self.access.functions.grantRole(self.get_auditor_role(), account)
        return self.build_transaction(fn, from_address)

    def build_revoke_auditor_transaction(
        self, address: str, from_address: Optional[str] = None
    ) -> Dict[str, Any]:
        """Prepare an unsigned role revocation for an external wallet provider."""
        account = Web3.to_checksum_address(address)
        fn = self.access.functions.revokeRole(self.get_auditor_role(), account)
        return self.build_transaction(fn, from_address)

    def _record_audit_fn(
        self,
        model_id: int,
        audit_type: str,
        result: str,
        score: int,
        report_hash: str,
        is_passed: bool,
    ):
        return self.audit.functions.recordAudit(
            model_id,
            audit_type,
            result,
            score,
            self._to_bytes32(report_hash),
            is_passed,
        )

    def build_record_audit_transaction(
        self,
        model_id: int,
        audit_type: str,
        result: str,
        score: int,
        report_hash: str,
        is_passed: bool,
        from_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Prepare an unsigned audit transaction for MetaMask or another wallet."""
        fn = self._record_audit_fn(
            model_id, audit_type, result, score, report_hash, is_passed
        )
        return self.build_transaction(fn, from_address)

    def record_audit(
        self,
        model_id: int,
        audit_type: str,
        result: str,
        score: int,
        report_hash: str,
        is_passed: bool,
    ) -> Dict[str, Any]:
        fn = self._record_audit_fn(
            model_id, audit_type, result, score, report_hash, is_passed
        )
        info = self._send_tx(fn)
        audit_id = self._event_id(
            self.audit, "AuditRecorded", "auditId", "auditCount"
        )
        return {"tx_hash": info.tx_hash, "audit_id": audit_id, "receipt": info}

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

    def store_inference(
        self, model_id: int, input_hash: str, output_hash: str
    ) -> Dict[str, Any]:
        fn = self._store_inference_fn(model_id, input_hash, output_hash)
        info = self._send_tx(fn)
        record_id = self._event_id(
            self.inference, "RecordStored", "recordId", "recordCount"
        )
        return {"tx_hash": info.tx_hash, "record_id": record_id, "receipt": info}

    def _store_inference_fn(
        self, model_id: int, input_hash: str, output_hash: str
    ):
        return self.inference.functions.storeRecord(
            int(model_id),
            self._to_bytes32(input_hash),
            self._to_bytes32(output_hash),
        )

    def build_store_inference_transaction(
        self,
        model_id: int,
        input_hash: str,
        output_hash: str,
        from_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.build_transaction(
            self._store_inference_fn(model_id, input_hash, output_hash),
            from_address,
        )

    def model_id_from_last_receipt(self) -> int:
        return self._event_id(
            self.registry, "ModelRegistered", "modelId", "modelCount"
        )

    def audit_id_from_last_receipt(self) -> int:
        return self._event_id(
            self.audit, "AuditRecorded", "auditId", "auditCount"
        )

    def record_id_from_last_receipt(self) -> int:
        return self._event_id(
            self.inference, "RecordStored", "recordId", "recordCount"
        )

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

    def verify_inference(
        self, record_id: int, input_hash: str, output_hash: str
    ) -> bool:
        return self.inference.functions.verifyRecord(
            record_id,
            self._to_bytes32(input_hash),
            self._to_bytes32(output_hash),
        ).call()

    # ------------------------------------------------------------------
    # Chain inspection (used by the ledger visualisation)
    # ------------------------------------------------------------------

    def get_block(self, block_identifier, full_transactions: bool = False) -> Dict[str, Any]:
        block = self.w3.eth.get_block(block_identifier, full_transactions=full_transactions)
        return dict(block)

    def get_latest_block_number(self) -> int:
        return self.w3.eth.block_number

    def collect_chain_events(self, from_block: int, to_block: int) -> Dict[int, List[Dict[str, Any]]]:
        """Decode our contracts' events across a block range.

        Returns ``{block_number: [event_descriptor, ...]}``. Each descriptor has
        a ``kind`` ("model" / "inference" / "audit"), a short label, and the
        decoded args. Used by the ledger visualisation to annotate blocks.
        """
        decoders = []
        if self.registry is not None:
            decoders.append(("model", self.registry.events.ModelRegistered, self._describe_model))
        if self.inference is not None:
            decoders.append(("inference", self.inference.events.RecordStored, self._describe_inference))
        if self.audit is not None:
            decoders.append(("audit", self.audit.events.AuditRecorded, self._describe_audit))

        out: Dict[int, List[Dict[str, Any]]] = {}
        start = max(from_block, 0)
        entries = []
        for kind, event, describe in decoders:
            for chunk_from in range(start, to_block + 1, self.LOG_CHUNK_BLOCKS):
                chunk_to = min(chunk_from + self.LOG_CHUNK_BLOCKS - 1, to_block)
                try:
                    logs = event().get_logs(from_block=chunk_from, to_block=chunk_to)
                except Exception as exc:
                    logger.debug("get_logs %s-%s failed: %s", chunk_from, chunk_to, exc)
                    continue
                for log in logs:
                    entries.append((
                        int(log["blockNumber"]),
                        int(log.get("transactionIndex", 0) or 0),
                        int(log.get("logIndex", 0) or 0),
                        {
                            "kind": kind,
                            "label": describe(log["args"]),
                            "tx_hash": _tx_hash_hex(log["transactionHash"]),
                            "args": {
                                k: self._jsonable(v)
                                for k, v in dict(log["args"]).items()
                            },
                        },
                    ))
        entries.sort(key=lambda e: (e[0], e[1], e[2]))
        for block_num, _, _, descriptor in entries:
            out.setdefault(block_num, []).append(descriptor)
        return out

    @staticmethod
    def _describe_model(args) -> str:
        return f"Model #{args['modelId']} registered: {args.get('modelName', '')}"

    @staticmethod
    def _describe_inference(args) -> str:
        return f"Inference #{args['recordId']} stored (model {args.get('modelId', '?')})"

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

    def _event_id(self, contract, event_name: str, arg_name: str, fallback_counter: str) -> int:
        """Resolve a new record id from the just-mined receipt's event log.

        Falls back to reading the on-chain counter if the log cannot be
        decoded (keeps behaviour robust across ABI variations).
        """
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

    @staticmethod
    def _to_bytes32(hex_str: str) -> bytes:
        return hash_to_bytes32(hex_str)
