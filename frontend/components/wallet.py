"""MetaMask connection, lightweight SIWE login, and browser transactions.

This is intentionally a local-demo implementation: the challenge and
authenticated principal live in Streamlit session state. The signed EIP-4361
message still proves control of the selected wallet; a production deployment
would move nonce/session storage to a dedicated backend and secure cookie.
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Optional

import streamlit as st
from eth_account import Account
from eth_account.messages import encode_defunct
from streamlit_browser_web3 import WalletHandler, wallet_get
from web3 import Web3

from core.config import Config
from core.wallet import WalletIdentity


_AUTH_KEY = "wallet_auth"
_CHALLENGE_KEY = "wallet_auth_challenge"
_AUTH_PENDING_KEY = "wallet_auth_pending"
_HANDLER_KEY = "_wallet_handler"
_TX_PREFIX = "wallet_tx:"


class AppRole(str, Enum):
    USER = "user"
    AUDITOR = "auditor"
    ADMIN = "admin"


@dataclass(frozen=True)
class AuthContext:
    wallet: WalletIdentity
    role: AppRole
    handler: WalletHandler

    @property
    def address(self) -> str:
        return self.wallet.address

    @property
    def can_write(self) -> bool:
        return self.role in (AppRole.AUDITOR, AppRole.ADMIN)


@dataclass(frozen=True)
class WalletTxResult:
    status: str
    tx_hash: Optional[str] = None
    error: Optional[str] = None


def _clear_auth() -> None:
    st.session_state.pop(_AUTH_KEY, None)
    st.session_state.pop(_CHALLENGE_KEY, None)
    st.session_state.pop(_AUTH_PENDING_KEY, None)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _new_challenge(address: str) -> dict[str, Any]:
    issued = datetime.now(timezone.utc)
    expires = issued + timedelta(minutes=5)
    nonce = secrets.token_hex(16)
    message = (
        f"{Config.SIWE_DOMAIN} wants you to sign in with your Ethereum account:\n"
        f"{address}\n\n"
        "Sign in to AI Audit. This request does not send a transaction or cost gas.\n\n"
        f"URI: {Config.SIWE_URI}\n"
        "Version: 1\n"
        f"Chain ID: {Config.CHAIN_ID}\n"
        f"Nonce: {nonce}\n"
        f"Issued At: {_iso(issued)}\n"
        f"Expiration Time: {_iso(expires)}"
    )
    return {
        "address": address,
        "nonce": nonce,
        "message": message,
        "expires_at": expires.timestamp(),
    }


def _verify_challenge(challenge: dict[str, Any], signature: str) -> str:
    if time.time() > float(challenge["expires_at"]):
        raise ValueError("The sign-in challenge expired. Request a new one.")
    recovered = Account.recover_message(
        encode_defunct(text=challenge["message"]),
        signature=signature,
    )
    expected = Web3.to_checksum_address(challenge["address"])
    if Web3.to_checksum_address(recovered) != expected:
        raise ValueError("The signature does not match the connected wallet.")
    return expected


def _resolve_role(wallet: WalletIdentity) -> AppRole:
    from core.blockchain import BlockchainService

    bc = BlockchainService(wallet=wallet)
    if bc.has_default_admin_role(wallet.address):
        return AppRole.ADMIN
    if bc.has_auditor_role(wallet.address):
        return AppRole.AUDITOR
    return AppRole.USER


def _network_request(handler: WalletHandler) -> None:
    request_key = "wallet-add-anvil"
    params = [
        {
            "chainId": hex(Config.CHAIN_ID),
            "chainName": "AI Audit Anvil",
            "nativeCurrency": {"name": "Test Ether", "symbol": "ETH", "decimals": 18},
            "rpcUrls": [Config.RPC_URL],
        }
    ]
    status, result = handler.request(
        "wallet_addEthereumChain",
        params,
        key=request_key,
    )
    if status == "pending":
        st.info("Confirm adding/switching the Anvil network in MetaMask.")
    elif status == "error":
        handler.forget(request_key)
        st.error(f"MetaMask network request failed: {result}")
    else:
        handler.forget(request_key)
        st.rerun()


def _render_login(handler: WalletHandler) -> Optional[AuthContext]:
    if handler.status == "not-available":
        st.error("MetaMask or another EIP-1193 browser wallet was not detected.")
        st.caption("Install/enable MetaMask and reload this page.")
        return None

    if handler.status != "connected":
        st.title("AI Audit")
        st.write("Connect a wallet to access the audit system.")
        if st.button("Connect MetaMask", type="primary", disabled=handler.busy):
            handler.connect()
        if handler.last_error:
            st.error(handler.last_error)
        return None

    address = Web3.to_checksum_address(handler.accounts[0])
    if handler.chain_id != Config.CHAIN_ID:
        _clear_auth()
        st.title("AI Audit")
        st.warning(
            f"Switch MetaMask to the local AI Audit network (chain ID "
            f"{Config.CHAIN_ID}). Current chain: {handler.chain_id or 'unknown'}."
        )
        if st.button("Add / switch to AI Audit Anvil", type="primary"):
            st.session_state["wallet_network_pending"] = True
            st.rerun()
        if st.session_state.get("wallet_network_pending"):
            _network_request(handler)
        return None

    auth = st.session_state.get(_AUTH_KEY)
    if auth:
        expired = time.time() > float(auth.get("expires_at", 0))
        changed = auth.get("address", "").lower() != address.lower()
        wrong_chain = int(auth.get("chain_id", -1)) != Config.CHAIN_ID
        if expired or changed or wrong_chain:
            _clear_auth()
            handler.forget("siwe-login")
            auth = None

    if not auth:
        st.title("AI Audit")
        st.write(f"Connected wallet: `{address}`")
        st.caption(
            "Sign a standard EIP-4361 message to prove control of this address. "
            "Signing is free and does not create a blockchain transaction."
        )

        if st.button("Sign in with Ethereum", type="primary", disabled=handler.busy):
            st.session_state[_CHALLENGE_KEY] = _new_challenge(address)
            st.session_state[_AUTH_PENDING_KEY] = True
            handler.forget("siwe-login")
            st.rerun()

        if st.session_state.get(_AUTH_PENDING_KEY):
            challenge = st.session_state.get(_CHALLENGE_KEY)
            if not challenge or challenge.get("address", "").lower() != address.lower():
                _clear_auth()
                st.error("The login challenge is no longer valid.")
                return None

            encoded = "0x" + challenge["message"].encode("utf-8").hex()
            status, result = handler.request(
                "personal_sign",
                [encoded, address],
                key="siwe-login",
            )
            if status == "pending":
                st.info("Confirm the sign-in message in MetaMask.")
            elif status == "error":
                handler.forget("siwe-login")
                _clear_auth()
                st.error(f"Wallet signature failed: {result}")
            else:
                try:
                    verified = _verify_challenge(challenge, result)
                    role = _resolve_role(
                        WalletIdentity.external(
                            wallet_id=verified.lower(),
                            label="MetaMask",
                            address=verified,
                            provider="metamask",
                        )
                    )
                except Exception as exc:
                    handler.forget("siwe-login")
                    _clear_auth()
                    st.error(f"Sign-in verification failed: {exc}")
                    return None

                st.session_state[_AUTH_KEY] = {
                    "address": verified,
                    "chain_id": Config.CHAIN_ID,
                    "role": role.value,
                    "expires_at": time.time()
                    + Config.SIWE_SESSION_MINUTES * 60,
                }
                st.session_state.pop(_CHALLENGE_KEY, None)
                st.session_state.pop(_AUTH_PENDING_KEY, None)
                handler.forget("siwe-login")
                st.rerun()
        return None

    wallet = WalletIdentity.external(
        wallet_id=address.lower(),
        label="MetaMask",
        address=address,
        provider="metamask",
    )
    # Re-read the role on every rerun so grant/revoke takes effect immediately.
    role = _resolve_role(wallet)
    st.session_state[_AUTH_KEY]["role"] = role.value
    return AuthContext(wallet=wallet, role=role, handler=handler)


def render_wallet_auth() -> Optional[AuthContext]:
    """Render the hidden provider every rerun and return an authenticated user."""
    handler = wallet_get()
    st.session_state[_HANDLER_KEY] = handler
    return _render_login(handler)


def render_wallet_sidebar(context: AuthContext) -> None:
    with st.sidebar:
        st.markdown("### Wallet")
        st.caption(f"`{context.address}`")
        st.success(context.role.value.upper())
        st.caption(f"Network: AI Audit Anvil ({Config.CHAIN_ID})")
        if st.button("Log out", use_container_width=True):
            _clear_auth()
            context.handler.forget("siwe-login")
            context.handler.disconnect()


def get_auth_context() -> AuthContext:
    auth = st.session_state.get(_AUTH_KEY)
    handler = st.session_state.get(_HANDLER_KEY)
    if not auth or handler is None:
        raise RuntimeError("Wallet is not authenticated")
    address = Web3.to_checksum_address(auth["address"])
    wallet = WalletIdentity.external(
        wallet_id=address.lower(),
        label="MetaMask",
        address=address,
        provider="metamask",
    )
    return AuthContext(wallet=wallet, role=AppRole(auth["role"]), handler=handler)


def require_auditor() -> AuthContext:
    context = get_auth_context()
    if not context.can_write:
        st.error("This operation requires AUDITOR_ROLE.")
        st.stop()
    return context


def _hex_quantity(value: Any) -> str:
    return hex(int(value))


def normalize_wallet_transaction(tx: dict[str, Any]) -> dict[str, Any]:
    """Convert a Web3.py transaction into an EIP-1193 request payload."""
    normalized: dict[str, Any] = {
        "from": Web3.to_checksum_address(tx["from"]),
        "to": Web3.to_checksum_address(tx["to"]),
        "data": tx.get("data", "0x"),
    }
    for key in ("value", "gas", "gasPrice", "maxFeePerGas", "maxPriorityFeePerGas"):
        if key in tx and tx[key] is not None:
            normalized[key] = _hex_quantity(tx[key])
    return normalized


def begin_wallet_transaction(key: str, tx: dict[str, Any]) -> None:
    st.session_state[_TX_PREFIX + key] = normalize_wallet_transaction(tx)
    st.rerun()


def poll_wallet_transaction(key: str) -> WalletTxResult:
    """Progress an asynchronous MetaMask transaction across Streamlit reruns."""
    context = get_auth_context()
    state_key = _TX_PREFIX + key
    tx = st.session_state.get(state_key)
    if not tx:
        return WalletTxResult(status="idle")

    status, result = context.handler.request(
        "eth_sendTransaction",
        [tx],
        key=f"tx:{key}",
    )
    if status == "pending":
        return WalletTxResult(status="pending")

    context.handler.forget(f"tx:{key}")
    st.session_state.pop(state_key, None)
    if status == "error":
        return WalletTxResult(status="error", error=str(result))
    return WalletTxResult(status="success", tx_hash=str(result))
