"""Automatic on-chain audit recording for auditor verification actions."""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.ui import explorer_link_md, friendly_error, get_bc
from components.wallet import (
    begin_wallet_transaction,
    complete_wallet_receipt,
    get_auth_context,
    poll_wallet_transaction,
)
from anchor_ml.core.hashing import canonical_json, sha256_json


_PENDING_KEY = "pending_automatic_audit"
_LAST_KEY = "last_automatic_audit"
_TX_KEY = "automatic-audit"


def render_automatic_audit_status() -> None:
    """Progress a queued audit transaction and display its latest result."""
    tx_state = poll_wallet_transaction(_TX_KEY)
    if tx_state.status == "pending":
        st.info("Confirm the automatic audit record in MetaMask.")
    elif tx_state.status == "error":
        st.session_state.pop(_PENDING_KEY, None)
        st.error(f"Automatic audit transaction rejected: {friendly_error(tx_state.error)}")
    elif tx_state.status == "success":
        try:
            receipt = complete_wallet_receipt(tx_state.tx_hash, key=_TX_KEY)
            bc = get_bc()
            audit_id = bc.audit_id_from_last_receipt()
            pending = st.session_state.pop(_PENDING_KEY, {})
            st.session_state[_LAST_KEY] = {
                "audit_id": audit_id,
                "operation": pending.get("operation", "verification"),
                "passed": pending.get("passed"),
                "tx_hash": tx_state.tx_hash,
                "gas": receipt.get("gas_used"),
            }
            st.rerun()
        except Exception as exc:
            st.error(friendly_error(exc))

    completed = st.session_state.get(_LAST_KEY)
    if completed:
        st.success(
            f"Audit #{completed['audit_id']} saved automatically after "
            f"{completed['operation']} "
            f"({'PASSED' if completed.get('passed') else 'FAILED'}). "
            f"TX: `{completed['tx_hash']}` {explorer_link_md(completed['tx_hash'])}"
        )


def queue_automatic_audit(
    *,
    model_id: int,
    operation: str,
    passed: bool,
    details: dict[str, Any],
) -> bool:
    """Queue a MetaMask-signed audit for an auditor/admin action.

    Public users may still perform read-only verification, but only addresses
    with AUDITOR_ROLE create authoritative audit records.
    """
    context = get_auth_context()
    if not context.can_write:
        return False

    report = {
        "operation": operation,
        "model_id": int(model_id),
        "passed": bool(passed),
        "details": details,
    }
    result_text = canonical_json(report)
    bc = get_bc()
    tx = bc.build_record_audit_transaction(
        model_id=int(model_id),
        audit_type=operation,
        result=result_text,
        score=100 if passed else 0,
        report_hash=sha256_json(report),
        is_passed=bool(passed),
    )
    st.session_state[_PENDING_KEY] = {
        "operation": operation,
        "passed": bool(passed),
        "report": report,
    }
    # Drop the previous banner so it cannot be mistaken for this action's audit.
    st.session_state.pop(_LAST_KEY, None)
    begin_wallet_transaction(
        _TX_KEY,
        tx,
        label=f"Record on-chain audit: {operation}",
    )
    return True
