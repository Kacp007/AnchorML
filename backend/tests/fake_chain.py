"""Test doubles for the chain: a scripted JSON-RPC provider and a project root.

``FakeProvider`` answers the JSON-RPC methods the backend uses, records every
call, and lets a test script failures. Wrapping it in a real ``Web3`` keeps
ABI encoding, error decoding and receipt formatting real.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from web3 import Web3
from web3.providers.base import BaseProvider

from core.context import resolve_context

ADDRESSES = {
    "AccessRegistry": "0x" + "a1" * 20,
    "AIModelRegistry": "0x" + "a2" * 20,
    "ModelAudit": "0x" + "a3" * 20,
    "InferenceStore": "0x" + "a4" * 20,
}
FRESH_KEY = "0x" + "11" * 32

_B32 = {"type": "bytes32"}
_U256 = {"type": "uint256"}
_ADDR = {"type": "address"}
_STR = {"type": "string"}


def _fn(name, inputs, outputs=(), mutability="nonpayable"):
    return {"type": "function", "name": name, "stateMutability": mutability,
            "inputs": [dict(t, name=f"a{i}") for i, t in enumerate(inputs)],
            "outputs": [dict(t, name="") for t in outputs]}


def _event(name, inputs):
    return {"type": "event", "name": name, "anonymous": False,
            "inputs": [dict(t, name=n, indexed=idx) for n, t, idx in inputs]}


_ROLE_ERROR = {"type": "error", "name": "AuditorRoleRequired",
               "inputs": [{"type": "address", "name": "account"}]}

ABIS = {
    "AccessRegistry": [
        _fn("AUDITOR_ROLE", [], [_B32], "view"),
        _fn("DEFAULT_ADMIN_ROLE", [], [_B32], "view"),
        _fn("hasRole", [_B32, _ADDR], [{"type": "bool"}], "view"),
    ],
    "AIModelRegistry": [
        _fn("registerModel", [_STR, _STR, _B32, _B32, _STR, _U256, _STR, _STR, _STR,
                              _B32, _STR], [_U256]),
        _fn("modelCount", [], [_U256], "view"),
        _event("ModelRegistered", [("modelId", _U256, True), ("modelName", _STR, False)]),
        _ROLE_ERROR,
    ],
    "ModelAudit": [
        _fn("auditCount", [], [_U256], "view"),
        _event("AuditRecorded", [("auditId", _U256, True), ("auditType", _STR, False)]),
    ],
    "InferenceStore": [
        _fn("storeRecord", [_U256, _B32, _B32], [_U256]),
        _fn("recordCount", [], [_U256], "view"),
        _fn("storeBatchRoot", [_B32, _U256, _U256], [_U256]),
        _fn("batchCount", [], [_U256], "view"),
        _fn("getBatch", [_U256], [_ADDR, {"type": "uint64"}, _U256, _B32, _U256], "view"),
        _fn("verifyBatchRecord", [_U256, _U256, _B32, _B32, {"type": "bytes32[]"}],
            [{"type": "bool"}], "view"),
        _event("RecordStored", [("recordId", _U256, True), ("modelId", _U256, False)]),
        _event("BatchRootStored", [("batchId", _U256, True), ("submitter", _ADDR, True),
                                   ("modelId", _U256, True), ("root", _B32, False),
                                   ("count", _U256, False), ("timestamp", _U256, False)]),
        _ROLE_ERROR,
    ],
}


class FakeProject:
    """A temporary project root with ABIs and deployment files."""

    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        for name, abi in ABIS.items():
            path = self.root / "artifacts" / "contracts" / f"{name}.sol" / f"{name}.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"abi": abi}), encoding="utf-8")

    def deploy(self, network: str, chain_id: int, deploy_block: int = 0) -> None:
        directory = self.root / "deployments"
        directory.mkdir(exist_ok=True)
        payload = {**ADDRESSES, "chainId": chain_id, "deployBlock": deploy_block}
        (directory / f"{network}.json").write_text(json.dumps(payload), encoding="utf-8")

    def context(self, network: str = "sepolia", **environ):
        env = {"TESTNET_PRIVATE_KEY": FRESH_KEY, **environ}
        return resolve_context(network, environ=env, root=self.root)

    def close(self) -> None:
        self._tmp.cleanup()


def rpc_error(message: str, data: Optional[str] = None, code: int = 3) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"__error__": error}


class FakeProvider(BaseProvider):
    """Scripted JSON-RPC node. Set attributes or ``handlers[method]``."""

    def __init__(self, chain_id: int = 11155111):
        super().__init__()
        self.chain_id = chain_id
        self.calls: List[tuple] = []
        self.block_number = 100
        self.base_fee: Optional[int] = 10**9
        self.gas_estimate: Any = 50_000
        self.receipts: Dict[str, Any] = {}
        self.blocks: Dict[int, Dict[str, Any]] = {}
        self.transactions: Dict[str, Dict[str, Any]] = {}
        self.handlers: Dict[str, Callable[[list], Any]] = {}
        self.sent: List[str] = []

    def methods(self) -> List[str]:
        return [method for method, _ in self.calls]

    # -- helpers --------------------------------------------------------
    def block(self, number: int) -> Dict[str, Any]:
        base = {"number": hex(number), "hash": "0x" + f"{number:064x}",
                "parentHash": "0x" + f"{max(number - 1, 0):064x}",
                "timestamp": hex(1_700_000_000 + 12 * number),
                "gasLimit": hex(30_000_000), "transactions": []}
        if self.base_fee is not None:
            base["baseFeePerGas"] = hex(self.base_fee)
        base.update(self.blocks.get(number, {}))
        return base

    def _answer(self, method: str, params: list) -> Any:
        if method in self.handlers:
            return self.handlers[method](params)
        if method == "eth_chainId":
            return hex(self.chain_id)
        if method == "eth_blockNumber":
            return hex(self.block_number)
        if method == "eth_getBlockByNumber":
            ident = params[0]
            number = self.block_number if ident in ("latest", "pending", "safe",
                                                    "finalized") else int(ident, 16)
            return self.block(number)
        if method == "eth_estimateGas":
            return self.gas_estimate if isinstance(self.gas_estimate, dict) else hex(self.gas_estimate)
        if method == "eth_getTransactionCount":
            return hex(7)
        if method == "eth_maxPriorityFeePerGas":
            return hex(2 * 10**9)
        if method == "eth_gasPrice":
            return hex(3 * 10**9)
        if method == "eth_sendRawTransaction":
            tx_hash = "0x" + f"{len(self.sent) + 1:064x}"
            self.sent.append(tx_hash)
            return tx_hash
        if method == "eth_getTransactionReceipt":
            return self.receipts.get(params[0])
        if method == "eth_getTransactionByHash":
            return self.transactions.get(params[0])
        if method == "eth_getLogs":
            return []
        raise NotImplementedError(method)

    def make_request(self, method, params):
        self.calls.append((method, list(params)))
        result = self._answer(method, list(params))
        if isinstance(result, dict) and "__error__" in result:
            return {"jsonrpc": "2.0", "id": 1, "error": result["__error__"]}
        return {"jsonrpc": "2.0", "id": 1, "result": result}

    def is_connected(self, show_traceback: bool = False) -> bool:
        return True


def receipt(tx_hash: str, *, block: int = 101, gas_used: int = 40_000,
            effective_gas_price: Optional[int] = 2 * 10**9, status: int = 1,
            **extra) -> Dict[str, Any]:
    data = {
        "transactionHash": tx_hash, "blockNumber": hex(block),
        "blockHash": "0x" + f"{block:064x}", "gasUsed": hex(gas_used),
        "cumulativeGasUsed": hex(gas_used), "status": hex(status), "logs": [],
        "transactionIndex": "0x0", "from": "0x" + "00" * 20, "to": ADDRESSES["InferenceStore"],
        "contractAddress": None, "logsBloom": "0x" + "00" * 256, "type": "0x2",
    }
    if effective_gas_price is not None:
        data["effectiveGasPrice"] = hex(effective_gas_price)
    data.update(extra)
    return data


def fake_web3(provider: FakeProvider) -> Web3:
    return Web3(provider)
