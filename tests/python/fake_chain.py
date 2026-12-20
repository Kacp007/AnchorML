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

from eth_abi import decode as abi_decode
from eth_abi import encode as abi_encode
from web3 import Web3
from web3.providers.base import BaseProvider

from anchor_ml.anchoring import merkle
from anchor_ml.core.context import resolve_context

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
        _fn("recordAudit", [_U256, _STR, _STR, _U256, _B32, {"type": "bool"}], [_U256]),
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

    def context(self, network: str = "baseSepolia", **environ):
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

    def __init__(self, chain_id: int = 84532):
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
        if method == "evm_snapshot":  # Anvil: ids count up from 0x0
            self.snapshots = getattr(self, "snapshots", 0) + 1
            return hex(self.snapshots - 1)
        if method == "evm_revert":
            return True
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


def selector(signature: str) -> str:
    return "0x" + Web3.keccak(text=signature)[:4].hex()


def error_string(reason: str) -> str:
    """Revert data of ``require(..., reason)``."""
    return selector("Error(string)") + abi_encode(["string"], [reason]).hex()


BATCH_ROOT_TOPIC = "0x" + Web3.keccak(
    text="BatchRootStored(uint256,address,uint256,bytes32,uint256,uint256)").hex().removeprefix("0x")


def batch_root_log(tx_hash: str, *, batch_id: int = 5, model_id: int = 9,
                   root: str = "0x" + "11" * 32, count: int = 4, block: int = 101,
                   submitter: str = "0x" + "ab" * 20) -> Dict[str, Any]:
    """The ``BatchRootStored`` log of a receipt."""
    return {
        "address": ADDRESSES["InferenceStore"], "blockNumber": hex(block),
        "blockHash": "0x" + f"{block:064x}", "transactionHash": tx_hash,
        "transactionIndex": "0x0", "logIndex": "0x0", "removed": False,
        "topics": [BATCH_ROOT_TOPIC, "0x" + f"{batch_id:064x}",
                   "0x" + "00" * 12 + submitter.removeprefix("0x"), "0x" + f"{model_id:064x}"],
        "data": "0x" + abi_encode(["bytes32", "uint256", "uint256"],
                                  [merkle.to_bytes32(root), count, 1_700_000_000]).hex(),
    }


class FakeBatchStore:
    """``InferenceStore``'s batch functions on a :class:`FakeProvider`.

    Every ``storeBatchRoot`` sent is anchored and mined at once (its receipt
    carries the event). ``getBatch``, ``batchCount`` and ``verifyBatchRecord``
    answer from what was anchored; the proof check uses ``merkle.py`` in place
    of OpenZeppelin's ``MerkleProof`` (the contract itself is tested in Hardhat).
    Any other transaction (e.g. a setup ``registerModel``) is mined without
    logs, and ``modelCount()`` answers :attr:`model_count`.
    """

    STORE = selector("storeBatchRoot(bytes32,uint256,uint256)")
    GET = selector("getBatch(uint256)")
    COUNT = selector("batchCount()")
    VERIFY = selector("verifyBatchRecord(uint256,uint256,bytes32,bytes32,bytes32[])")
    MODEL_COUNT = selector("modelCount()")
    ROOT_GAS = 151_879
    VERIFY_GAS = 31_234

    def __init__(self, provider: FakeProvider, *, submitter: str = "0x" + "ab" * 20):
        self.provider = provider
        self.submitter = submitter
        # batch id -> (model id, root bytes, count)
        self.batches: Dict[int, tuple] = {}
        # Set to an rpc_error(...) to make eth_sendRawTransaction fail.
        self.send_error: Optional[Dict[str, Any]] = None
        # Mine the next roots with status 0.
        self.revert = False
        # Force verifyBatchRecord's answer (None: check the proof).
        self.verdict: Optional[bool] = None
        self.model_count = 3
        self._estimated: Optional[tuple] = None
        provider.handlers.update({
            "eth_estimateGas": self._estimate,
            "eth_sendRawTransaction": self._send,
            "eth_call": self._call,
        })

    @staticmethod
    def _data(params: list) -> str:
        return params[0].get("data") or params[0].get("input") or "0x"

    def _estimate(self, params: list) -> Any:
        data = self._data(params)
        self._estimated = None
        if data.startswith(self.STORE):
            self._estimated = abi_decode(["bytes32", "uint256", "uint256"], bytes.fromhex(data[10:]))
        if data.startswith(self.VERIFY):
            return hex(self.VERIFY_GAS)
        return hex(150_000)

    def _send(self, params: list) -> Any:
        if self.send_error is not None:
            return self.send_error
        tx_hash = "0x" + f"{len(self.provider.sent) + 1:064x}"
        self.provider.sent.append(tx_hash)
        block = self.provider.block_number + 1
        if self._estimated is None:  # not a storeBatchRoot
            self.provider.receipts[tx_hash] = receipt(tx_hash, block=block)
            return tx_hash
        root, count, model_id = self._estimated
        if self.revert:
            self.provider.receipts[tx_hash] = receipt(tx_hash, block=block, status=0)
            return tx_hash
        batch_id = len(self.batches) + 1
        self.batches[batch_id] = (model_id, root, count)
        self.provider.receipts[tx_hash] = receipt(
            tx_hash, block=block, gas_used=self.ROOT_GAS,
            logs=[batch_root_log(tx_hash, batch_id=batch_id, model_id=model_id,
                                 root="0x" + root.hex(), count=count, block=block,
                                 submitter=self.submitter)])
        return tx_hash

    def _invalid_batch(self) -> Dict[str, Any]:
        return rpc_error("execution reverted: Invalid batch ID", error_string("Invalid batch ID"))

    def _call(self, params: list) -> Any:
        data = self._data(params)
        args = bytes.fromhex(data[10:])
        if data.startswith(self.COUNT):
            return "0x" + abi_encode(["uint256"], [len(self.batches)]).hex()
        if data.startswith(self.MODEL_COUNT):
            return "0x" + abi_encode(["uint256"], [self.model_count]).hex()
        if data.startswith(self.GET):
            (batch_id,) = abi_decode(["uint256"], args)
            if batch_id not in self.batches:
                return self._invalid_batch()
            model_id, root, count = self.batches[batch_id]
            return "0x" + abi_encode(
                ["address", "uint64", "uint256", "bytes32", "uint256"],
                [self.submitter, 1_700_000_000, model_id, root, count]).hex()
        if data.startswith(self.VERIFY):
            batch_id, index, input_hash, output_hash, proof = abi_decode(
                ["uint256", "uint256", "bytes32", "bytes32", "bytes32[]"], args)
            if batch_id not in self.batches:
                return self._invalid_batch()
            model_id, root, count = self.batches[batch_id]
            ok = index < count and merkle.verify(
                root, merkle.leaf_hash(model_id, index, input_hash, output_hash), proof)
            if self.verdict is not None:
                ok = self.verdict
            return "0x" + abi_encode(["bool"], [ok]).hex()
        raise NotImplementedError(f"eth_call {data[:10]}")
