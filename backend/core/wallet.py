"""The authenticated wallet behind a request, and wallet-transaction outcomes.

Keeping this separate from ``BlockchainService`` is what lets the service work
with an address it cannot sign for: the browser wallet proves control of the
address via SIWE, Python builds transactions for it, and MetaMask signs them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


@dataclass(frozen=True)
class WalletIdentity:
    """An address whose control has been proven, and by which provider.

    Frozen so it can key the cached service instance, and deliberately without
    a private key: nothing server-side is able to sign on this address's behalf.
    """

    address: str
    provider: str

    @classmethod
    def external(cls, address: str, provider: str) -> "WalletIdentity":
        return cls(address=address, provider=provider)


@dataclass(frozen=True)
class WalletTxOutcome:
    """Where a browser-wallet transaction stands after one rerun."""

    status: str  # "pending" | "success" | "error"
    tx_hash: Optional[str] = None
    error: Optional[str] = None
    # True when the hash came from the chain, not from the wallet's reply.
    recovered: bool = False


def resolve_wallet_transaction(
    status: str,
    result: Any,
    tx: Dict[str, Any],
    prompt_block: Optional[int],
    find_sent: Callable[[Dict[str, Any], int], Optional[str]],
) -> WalletTxOutcome:
    """Decide what a wallet ``eth_sendTransaction`` reply means.

    A transaction counts as confirmed only when the wallet returned its hash,
    or -- after an error, which is how MetaMask reports Streamlit's iframe
    replaying an already-sent request -- when a matching transaction was mined
    strictly after *prompt_block*, the latest block when the prompt opened.
    While the request is pending nothing is searched: an identical earlier
    transaction must never stand in for one the user has not signed yet.
    """
    if status == "pending":
        return WalletTxOutcome("pending")
    if status != "error":
        return WalletTxOutcome("success", tx_hash=str(result))
    if prompt_block is not None:
        try:
            recovered = find_sent(tx, int(prompt_block))
        except Exception:
            recovered = None
        if recovered:
            return WalletTxOutcome("success", tx_hash=recovered, recovered=True)
    return WalletTxOutcome("error", error=str(result))
