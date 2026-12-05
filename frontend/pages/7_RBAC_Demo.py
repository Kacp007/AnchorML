"""Administrator role management via MetaMask."""

import bootstrap  # noqa: F401

import streamlit as st
from web3 import Web3

from components.ui import friendly_error, get_bc, hash_field, node_status, page_header
from components.wallet import (
    AppRole,
    begin_wallet_transaction,
    complete_wallet_receipt,
    get_auth_context,
    poll_wallet_transaction,
)


page_header(
    "Access control",
    "Role changes are signed by the connected MetaMask account. Verification "
    "actions create their audit records automatically.",
)

context = get_auth_context()
bc = get_bc()
if not node_status(bc):
    st.stop()


def _finish_role_transaction() -> None:
    tx_state = poll_wallet_transaction("role-change")
    if tx_state.status == "pending":
        st.info("Confirm the role change in MetaMask.")
    elif tx_state.status == "error":
        st.error(f"Role transaction rejected: {friendly_error(tx_state.error)}")
    elif tx_state.status == "success":
        try:
            complete_wallet_receipt(tx_state.tx_hash, key="role-change")
            pending = st.session_state.pop("pending_role_change", {})
            st.session_state["rbac_last_tx"] = {
                "message": pending.get("message", "Role updated."),
                "tx_hash": tx_state.tx_hash,
            }
            st.rerun()
        except Exception as exc:
            st.error(friendly_error(exc))


_finish_role_transaction()

is_admin = context.role == AppRole.ADMIN
col1, col2, col3 = st.columns(3)
col1.metric("Wallet", f"{context.address[:8]}…{context.address[-6:]}")
col2.metric("Admin role", "YES" if is_admin else "NO")
col3.metric("Auditor role", "YES" if context.can_write else "NO")
hash_field("Transaction sender (msg.sender)", context.address)

last_tx = st.session_state.get("rbac_last_tx")
if last_tx:
    st.success(last_tx["message"])
    hash_field("Transaction hash", last_tx["tx_hash"], tx=True)

st.divider()
st.subheader("Manage AUDITOR_ROLE")

if is_admin:
    target_address = st.text_input(
        "Wallet address",
        placeholder="0x...",
        help="Paste an address imported into MetaMask, for example Anvil account #2.",
    ).strip()
    target_valid = Web3.is_address(target_address)
    target_has_role = (
        bc.has_auditor_role(Web3.to_checksum_address(target_address))
        if target_valid
        else False
    )
    if target_address and not target_valid:
        st.error("Enter a valid Ethereum address.")
    elif target_valid:
        st.caption(
            "Current role: "
            + ("AUDITOR" if target_has_role else "read-only USER")
        )

    grant_col, revoke_col = st.columns(2)
    with grant_col:
        if st.button(
            "Grant AUDITOR_ROLE",
            disabled=not target_valid or target_has_role,
            width="stretch",
        ):
            target = Web3.to_checksum_address(target_address)
            st.session_state["pending_role_change"] = {
                "message": f"AUDITOR_ROLE granted to {target}."
            }
            begin_wallet_transaction(
                "role-change",
                bc.build_grant_auditor_transaction(target),
                label=f"Grant AUDITOR_ROLE to {target[:10]}…",
            )
    with revoke_col:
        if st.button(
            "Revoke AUDITOR_ROLE",
            disabled=not target_valid or not target_has_role,
            width="stretch",
        ):
            target = Web3.to_checksum_address(target_address)
            st.session_state["pending_role_change"] = {
                "message": f"AUDITOR_ROLE revoked from {target}."
            }
            begin_wallet_transaction(
                "role-change",
                bc.build_revoke_auditor_transaction(target),
                label=f"Revoke AUDITOR_ROLE from {target[:10]}…",
            )
else:
    st.info("Only DEFAULT_ADMIN_ROLE can grant or revoke auditor access.")
