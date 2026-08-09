"""The authenticated wallet behind a request.

Keeping this separate from ``BlockchainService`` is what lets the service work
with an address it cannot sign for: the browser wallet proves control of the
address via SIWE, Python builds transactions for it, and MetaMask signs them.
"""

from __future__ import annotations

from dataclasses import dataclass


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
