"""
Blockchain Service
Sends real transactions and reads state from the deployed smart contracts
via Web3.py.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from web3 import Web3

from config import Config

logger = logging.getLogger(__name__)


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
    model_id: str


class BlockchainService:
    """Talks to the three deployed contracts over JSON-RPC."""

    def __init__(
        self,
        rpc_url: Optional[str] = None,
        private_key: Optional[str] = None,
    ):
        self.w3 = Web3(Web3.HTTPProvider(rpc_url or Config.RPC_URL))
        self._private_key = private_key or Config.PRIVATE_KEY
        self._account = self.w3.eth.account.from_key(self._private_key)
        self.address = self._account.address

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
        artifact_path = (
            Config.ARTIFACTS_DIR
            / "contracts"
            / f"{contract_name}.sol"
            / f"{contract_name}.json"
        )
        with open(artifact_path) as f:
            return json.load(f)["abi"]

    def _send_tx(self, fn) -> str:
        """Build, sign and send a contract function call. Returns tx hash."""
        tx = fn.build_transaction(
            {
                "from": self.address,
                "nonce": self.w3.eth.get_transaction_count(self.address),
                "gas": 3_000_000,
                "gasPrice": self.w3.eth.gas_price,
                "chainId": self.w3.eth.chain_id,
            }
        )
        signed = self.w3.eth.account.sign_transaction(tx, self._private_key)
        tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
        logger.info("TX %s mined in block %s", tx_hash.hex(), receipt.blockNumber)
        return tx_hash.hex()

    @property
    def is_connected(self) -> bool:
        return self.w3.is_connected()

    # ------------------------------------------------------------------
    # AIModelRegistry
    # ------------------------------------------------------------------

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
    ) -> Dict[str, Any]:
        model_hash_b32 = self._to_bytes32(model_hash)
        dataset_hash_b32 = self._to_bytes32(dataset_hash)

        fn = self.registry.functions.registerModel(
            model_name,
            model_version,
            model_hash_b32,
            dataset_hash_b32,
            training_params,
            accuracy,
            ipfs_cid,
            model_type,
            description,
        )
        tx_hash = self._send_tx(fn)
        model_count = self.registry.functions.modelCount().call()
        return {"tx_hash": tx_hash, "model_id": model_count}

    def get_model(self, model_id: int) -> ModelRecord:
        raw = self.registry.functions.getModel(model_id).call()
        return ModelRecord(
            model_id=model_id,
            model_name=raw[0],
            model_version=raw[1],
            model_hash=raw[2].hex() if isinstance(raw[2], bytes) else raw[2],
            dataset_hash=raw[3].hex() if isinstance(raw[3], bytes) else raw[3],
            training_params=raw[4],
            accuracy=raw[5],
            ipfs_cid=raw[6],
            owner=raw[7],
            timestamp=raw[8],
            model_type=raw[9],
            description=raw[10],
            is_active=raw[11],
        )

    def get_model_count(self) -> int:
        return self.registry.functions.modelCount().call()

    def verify_model_hash(self, model_id: int, model_hash: str) -> bool:
        return self.registry.functions.verifyModelHash(
            model_id, self._to_bytes32(model_hash)
        ).call()

    def get_models_by_owner(self, owner: str) -> List[int]:
        return self.registry.functions.getModelsByOwner(
            Web3.to_checksum_address(owner)
        ).call()

    # ------------------------------------------------------------------
    # ModelAudit
    # ------------------------------------------------------------------

    def record_audit(
        self,
        model_id: int,
        audit_type: str,
        result: str,
        score: int,
        report_hash: str,
        is_passed: bool,
    ) -> Dict[str, Any]:
        fn = self.audit.functions.recordAudit(
            model_id, audit_type, result, score, report_hash, is_passed
        )
        tx_hash = self._send_tx(fn)
        audit_count = self.audit.functions.auditCount().call()
        return {"tx_hash": tx_hash, "audit_id": audit_count}

    def get_audit(self, audit_id: int) -> AuditRecord:
        raw = self.audit.functions.getAudit(audit_id).call()
        return AuditRecord(
            audit_id=audit_id,
            model_id=raw[0],
            auditor=raw[1],
            timestamp=raw[2],
            audit_type=raw[3],
            result=raw[4],
            score=raw[5],
            report_hash=raw[6],
            is_passed=raw[7],
        )

    def get_audit_count(self) -> int:
        return self.audit.functions.auditCount().call()

    def get_audits_by_model(self, model_id: int) -> List[int]:
        return self.audit.functions.getAuditsByModel(model_id).call()

    # ------------------------------------------------------------------
    # InferenceStore
    # ------------------------------------------------------------------

    def store_inference(
        self, model_id: str, input_hash: str, output_hash: str
    ) -> Dict[str, Any]:
        fn = self.inference.functions.storeRecord(
            model_id,
            self._to_bytes32(input_hash),
            self._to_bytes32(output_hash),
        )
        tx_hash = self._send_tx(fn)
        count = self.inference.functions.recordCount().call()
        return {"tx_hash": tx_hash, "record_id": count}

    def get_inference(self, record_id: int) -> InferenceRecord:
        raw = self.inference.functions.getRecord(record_id).call()
        return InferenceRecord(
            record_id=record_id,
            user=raw[0],
            input_hash=raw[1].hex() if isinstance(raw[1], bytes) else raw[1],
            output_hash=raw[2].hex() if isinstance(raw[2], bytes) else raw[2],
            timestamp=raw[3],
            model_id=raw[4],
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

    def get_records_by_user(self, user: str) -> List[int]:
        return self.inference.functions.getRecordsByUser(
            Web3.to_checksum_address(user)
        ).call()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _to_bytes32(hex_str: str) -> bytes:
        clean = hex_str.replace("0x", "")
        if len(clean) != 64:
            raise ValueError(
                f"Expected 64 hex chars for bytes32, got {len(clean)}"
            )
        return bytes.fromhex(clean)
