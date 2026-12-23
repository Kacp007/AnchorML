"""The network a run talks to: :func:`describe_network` (chain, client, block
time, finality lag, RPC host without secrets), written into the run file.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
from urllib.parse import urlparse

from anchor_ml.core.networks import FinalityMode, NetworkProfile


NETWORK_COLUMNS = [
    "network", "display_name", "layer", "stack", "chain_id", "settlement",
    "client_version", "rpc_peer_count", "network_nodes", "network_nodes_source",
    "avg_block_time_s", "block_sample", "block_gas_limit", "base_fee_gwei_start",
    "safe_lag_blocks", "finality_lag_blocks", "finality_lag_s", "finality_mode",
    "finality_semantics", "rpc_host", "account", "receipt_poll_s",
    "finality_poll_s", "evm_snapshots",
]


def rpc_host(url: str) -> str:
    """Host of the RPC URL without path or query (provider keys live there)."""
    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        return f"{host}:{parsed.port}" if parsed.port else host
    except Exception:
        return ""


def describe_offline(profile: NetworkProfile) -> Dict[str, Any]:
    """The network columns of a run that never talks to the chain: only what
    the profile says, no RPC call."""
    info: Dict[str, Any] = {col: "" for col in NETWORK_COLUMNS}
    info.update(
        network=profile.key,
        display_name=profile.display_name,
        layer=profile.layer,
        stack=profile.stack,
        chain_id=profile.chain_id,
        settlement=profile.settlement,
        network_nodes="n/a",
        network_nodes_source="local measurement, no chain access",
        evm_snapshots="off",
    )
    return info


def describe_network(
    w3,
    profile: NetworkProfile,
    *,
    account: str = "",
    rpc_url: str = "",
    network_nodes: Optional[str] = None,
    network_nodes_source: Optional[str] = None,
    block_sample: int = 100,
    evm_snapshots: bool = False,
) -> Dict[str, Any]:
    """Snapshot of the chain and the RPC endpoint the run talks to.

    The block time is the average over the last *block_sample* blocks,
    computed from two headers (latest and latest - N), so a dry run stays
    cheap on a rate-limited RPC. JSON-RPC cannot report how many nodes a
    public network has; that number comes from the caller together with its
    source. ``rpc_peer_count`` is the RPC node's own peer count, which hosted
    providers often hide. ``evm_snapshots`` says whether the run reverts the
    chain to a snapshot before every cell visit (``per_visit``) or not.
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
        "evm_snapshots": "per_visit" if evm_snapshots else "off",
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
    # A dev node mines a block per transaction: the timestamps between two
    # headers measure idle time, not a block time.
    if profile.finality_mode is FinalityMode.INSTANT:
        span = 0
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
