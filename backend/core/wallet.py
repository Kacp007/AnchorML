"""Wallet identities used by the local RBAC demo.

The application currently signs demo transactions server-side with Anvil test
keys.  Keeping the identity separate from ``BlockchainService`` leaves a small
seam for a future browser wallet/SIWE implementation: an external identity can
carry a verified address without ever exposing its private key to Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from eth_account import Account


@dataclass(frozen=True)
class WalletIdentity:
    """An authenticated wallet address and its signing mechanism."""

    wallet_id: str
    label: str
    address: str
    provider: str
    private_key: Optional[str] = None

    @property
    def can_sign_locally(self) -> bool:
        return bool(self.private_key)

    @classmethod
    def local(
        cls, wallet_id: str, label: str, private_key: str
    ) -> "WalletIdentity":
        account = Account.from_key(private_key)
        return cls(
            wallet_id=wallet_id,
            label=label,
            address=account.address,
            provider="anvil-demo",
            private_key=private_key,
        )

    @classmethod
    def external(
        cls, wallet_id: str, label: str, address: str, provider: str
    ) -> "WalletIdentity":
        """Create an address-only identity for a future MetaMask/SIWE provider."""
        return cls(
            wallet_id=wallet_id,
            label=label,
            address=address,
            provider=provider,
            private_key=None,
        )


# Publicly known mnemonic used by the default Anvil/Hardhat development chain.
# It must never be used on a public network or to hold assets of any value.
_DEMO_MNEMONIC = "test test test test test test test test test test test junk"
_DEMO_WALLETS = {
    "admin": ("Admin (Anvil #0)", 0),
    "auditor": ("Auditor (Anvil #1)", 1),
    "user": ("User (Anvil #2)", 2),
}


def demo_wallets() -> Dict[str, WalletIdentity]:
    """Return deterministic local identities keyed by their UI identifier."""
    Account.enable_unaudited_hdwallet_features()
    return {
        wallet_id: WalletIdentity.local(
            wallet_id,
            label,
            Account.from_mnemonic(
                _DEMO_MNEMONIC,
                account_path=f"m/44'/60'/0'/0/{account_index}",
            ).key.hex(),
        )
        for wallet_id, (label, account_index) in _DEMO_WALLETS.items()
    }
