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

from anchor_ml.core.config import Config
from anchor_ml.chain.wallet import WalletIdentity, resolve_wallet_transaction


_AUTH_KEY = "wallet_auth"
_CHALLENGE_KEY = "wallet_auth_challenge"
_AUTH_PENDING_KEY = "wallet_auth_pending"
_HANDLER_KEY = "_wallet_handler"
_TX_PREFIX = "wallet_tx:"
_TX_META_PREFIX = "wallet_tx_meta:"
_PENDING_OP_KEY = "wallet_pending_operation"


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
        "Sign in to anchor-ml. This request does not send a transaction or cost gas.\n\n"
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


def _metamask_identity(address: str) -> WalletIdentity:
    return WalletIdentity.external(
        address=Web3.to_checksum_address(address), provider="metamask"
    )


def _resolve_role(wallet: WalletIdentity) -> AppRole:
    from components.ui import get_bc

    bc = get_bc(wallet)
    if bc.has_default_admin_role(wallet.address):
        return AppRole.ADMIN
    if bc.has_auditor_role(wallet.address):
        return AppRole.AUDITOR
    return AppRole.USER


_NETWORK_ADD_KEY = "wallet_network_add"


def _add_chain_params() -> list[dict[str, Any]]:
    profile = Config.PROFILE
    params: dict[str, Any] = {
        "chainId": hex(Config.CHAIN_ID),
        "chainName": profile.display_name,
        "nativeCurrency": {"name": "Test Ether", "symbol": "ETH", "decimals": 18},
        # The public RPC from the profile, never Config.RPC_URL: that one may
        # embed a provider API key and would be stored in the user's wallet.
        "rpcUrls": [profile.public_rpc_url],
    }
    if profile.explorer_url:
        params["blockExplorerUrls"] = [profile.explorer_url]
    return [params]


def _is_unknown_chain_error(result: Any) -> bool:
    text = str(result)
    return "4902" in text or "nrecognized chain" in text or "not been added" in text


def _network_request(handler: WalletHandler) -> None:
    """Switch MetaMask to the configured chain, adding it when unknown.

    On a public testnet a switch is tried first: MetaMask may know the chain
    already. The local Anvil chain, and a testnet MetaMask reports as unknown,
    need ``wallet_addEthereumChain``, which also switches.
    """
    adding = st.session_state.get(_NETWORK_ADD_KEY) or not Config.IS_PUBLIC_NETWORK
    if adding:
        request_key = "wallet-add-network"
        method, params = "wallet_addEthereumChain", _add_chain_params()
    else:
        request_key = "wallet-switch-network"
        method, params = "wallet_switchEthereumChain", [{"chainId": hex(Config.CHAIN_ID)}]

    status, result = handler.request(method, params, key=request_key)
    if status == "pending":
        st.info(f"Confirm switching to {Config.PROFILE.display_name} in MetaMask.")
    elif status == "error":
        handler.forget(request_key)
        if not adding and _is_unknown_chain_error(result):
            st.session_state[_NETWORK_ADD_KEY] = True
            st.rerun()
        st.session_state.pop(_NETWORK_ADD_KEY, None)
        st.error(f"MetaMask network request failed: {Config.redact(result)}")
    else:
        handler.forget(request_key)
        st.session_state.pop(_NETWORK_ADD_KEY, None)
        st.rerun()


def network_label() -> str:
    profile = Config.PROFILE
    return f"{profile.display_name} · {profile.layer} · chain {Config.CHAIN_ID}"


def _render_login(handler: WalletHandler) -> Optional[AuthContext]:
    if handler.status == "not-available":
        st.error("MetaMask or another EIP-1193 browser wallet was not detected.")
        st.caption("Install/enable MetaMask and reload this page.")
        return None

    if handler.status != "connected":
        st.title("anchor-ml")
        st.write("Connect a wallet to access the audit system.")
        if st.button("Connect MetaMask", type="primary", disabled=handler.busy):
            handler.connect()
        if handler.last_error:
            st.error(handler.last_error)
        return None

    address = Web3.to_checksum_address(handler.accounts[0])
    if handler.chain_id != Config.CHAIN_ID:
        _clear_auth()
        st.title("anchor-ml")
        st.warning(
            f"Switch MetaMask to {Config.PROFILE.display_name} (chain ID "
            f"{Config.CHAIN_ID}). Current chain: {handler.chain_id or 'unknown'}."
        )
        if st.button(f"Switch to {Config.PROFILE.display_name}", type="primary"):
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
        st.title("anchor-ml")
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
                st.error(f"Wallet signature failed: {Config.redact(result)}")
            else:
                try:
                    verified = _verify_challenge(challenge, result)
                    role = _resolve_role(_metamask_identity(verified))
                except Exception as exc:
                    handler.forget("siwe-login")
                    _clear_auth()
                    from components.ui import friendly_error

                    st.error(f"Sign-in failed: {friendly_error(exc)}")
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

    wallet = _metamask_identity(address)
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
        st.caption(f"Network: {network_label()}")
        pending = pending_wallet_operation()
        if pending:
            st.warning(f"MetaMask: {pending['label']}")
        if st.button("Log out", width="stretch"):
            _clear_auth()
            context.handler.forget("siwe-login")
            context.handler.disconnect()


def get_auth_context() -> AuthContext:
    auth = st.session_state.get(_AUTH_KEY)
    handler = st.session_state.get(_HANDLER_KEY)
    if not auth or handler is None:
        raise RuntimeError("Wallet is not authenticated")
    wallet = _metamask_identity(auth["address"])
    return AuthContext(wallet=wallet, role=AppRole(auth["role"]), handler=handler)


def require_auditor() -> AuthContext:
    context = get_auth_context()
    if not context.can_write:
        st.error("This operation requires AUDITOR_ROLE.")
        st.stop()
    return context


def _hex_quantity(value: Any) -> str:
    return hex(int(value))


def _to_hex_data(value: Any) -> str:
    from anchor_ml.chain import canonical_calldata

    return canonical_calldata(value)


def normalize_wallet_transaction(tx: dict[str, Any]) -> dict[str, Any]:
    """Convert a Web3.py transaction into a minimal EIP-1193 payload.

    Nonce, gas and gasPrice are left to MetaMask. Pinning a Python-side nonce
    or Anvil's gas price is what makes the second (replayed) popup fail after
    the first send already mined.
    """
    normalized: dict[str, Any] = {
        "from": Web3.to_checksum_address(tx["from"]),
        "to": Web3.to_checksum_address(tx["to"]),
        "data": _to_hex_data(tx.get("data", "0x")),
        "chainId": hex(Config.CHAIN_ID),
    }
    value = tx.get("value") or 0
    if int(value) != 0:
        normalized["value"] = _hex_quantity(value)
    return normalized


def _current_block() -> Optional[int]:
    from components.ui import get_bc

    try:
        return int(get_bc().get_latest_block_number())
    except Exception:
        return None


def begin_wallet_transaction(
    key: str, tx: dict[str, Any], *, label: str = ""
) -> None:
    st.session_state[_TX_PREFIX + key] = normalize_wallet_transaction(tx)
    st.session_state[_TX_META_PREFIX + key] = {
        "label": label or key.replace("-", " "),
        "prompted_at": time.perf_counter(),
        # Only a transaction mined at or after this block can be the one the
        # user is about to sign (see resolve_wallet_transaction).
        "prompt_block": _current_block(),
    }
    st.session_state[_PENDING_OP_KEY] = {
        "key": key,
        "label": label or key.replace("-", " "),
    }
    st.rerun()


def wallet_transaction_pending(key: str) -> bool:
    """True while *key*'s transaction is still waiting to be signed or mined.

    Lets a page tell "you have not confirmed this yet" apart from "you rejected
    it", so a result is never shown as anchored when no signature happened.
    """
    return (_TX_PREFIX + key) in st.session_state


def pending_wallet_operation() -> Optional[dict[str, str]]:
    """The in-flight MetaMask operation, if any."""
    pending = st.session_state.get(_PENDING_OP_KEY)
    if not pending:
        return None
    if not wallet_transaction_pending(pending.get("key", "")):
        return None
    return pending


def render_pending_wallet_prompt() -> None:
    """Always-visible banner so a late MetaMask popup is not a mystery."""
    pending = pending_wallet_operation()
    if not pending:
        return
    st.warning(
        f"**Waiting for MetaMask:** {pending['label']}. "
        "Confirm or reject the request in the wallet popup. If you already "
        "confirmed and this banner is still here, click the button below — "
        "the first send may have mined even when MetaMask reports a later "
        "replay as failed."
    )
    if st.button("I confirmed — check the chain", type="primary"):
        st.rerun()


def _clear_wallet_tx(key: str, *, keep_meta: bool = False) -> dict[str, Any]:
    context = get_auth_context()
    context.handler.forget(f"tx:{key}")
    st.session_state.pop(_TX_PREFIX + key, None)
    pending = st.session_state.get(_PENDING_OP_KEY) or {}
    if pending.get("key") == key:
        st.session_state.pop(_PENDING_OP_KEY, None)
    if keep_meta:
        return st.session_state.get(_TX_META_PREFIX + key, {})
    return st.session_state.pop(_TX_META_PREFIX + key, {})


def _timings_for_receipt(receipt, meta: dict[str, Any], confirmed_at: float) -> dict[str, Any]:
    data = receipt.as_dict()
    prompted_at = meta.get("prompted_at")
    if not isinstance(prompted_at, (int, float)):
        return data
    mined_at = time.perf_counter()
    data["sign_ms"] = round(max(0.0, confirmed_at - prompted_at) * 1000, 3)
    # Broadcast happens inside MetaMask; it is not a separate Python step.
    data["submit_ms"] = 0.0
    data["mined_ms"] = round(max(0.0, mined_at - confirmed_at) * 1000, 3)
    data["total_ms"] = round(max(0.0, mined_at - prompted_at) * 1000, 3)
    return data


def complete_wallet_receipt(tx_hash: str, *, key: str):
    """Wait for a browser-signed tx and attach MetaMask-path timings."""
    from components.ui import get_bc

    meta = st.session_state.pop(_TX_META_PREFIX + key, {})
    confirmed_at = time.perf_counter()
    receipt = get_bc().wait_for_transaction(tx_hash)
    return _timings_for_receipt(receipt, meta, confirmed_at)


def poll_wallet_transaction(key: str) -> WalletTxResult:
    """Progress an asynchronous MetaMask transaction across Streamlit reruns."""
    context = get_auth_context()
    state_key = _TX_PREFIX + key
    tx = st.session_state.get(state_key)
    if not tx:
        return WalletTxResult(status="idle")

    from components.ui import get_bc

    status, result = context.handler.request(
        "eth_sendTransaction",
        [tx],
        key=f"tx:{key}",
    )
    meta = st.session_state.get(_TX_META_PREFIX + key, {})
    outcome = resolve_wallet_transaction(
        status,
        result,
        tx,
        meta.get("prompt_block"),
        lambda sent, after: get_bc().find_sent_transaction(sent, after_block=after),
    )
    if outcome.status == "pending":
        return WalletTxResult(status="pending")
    if outcome.status == "error":
        _clear_wallet_tx(key)
        return WalletTxResult(status="error", error=Config.redact(outcome.error))
    _clear_wallet_tx(key, keep_meta=True)
    return WalletTxResult(status="success", tx_hash=outcome.tx_hash)
