"""Before a run: :func:`preflight` (chain id, role and balance checks plus a
cost estimate of the planned calls) and :func:`check_inference_store`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence

from anchor_ml.chain import ContractCall
from anchor_ml.measurement.transactions import WEI_PER_ETH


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
