"""
Shared Streamlit UI helpers.

Centralising these keeps the pages consistent (headers, hash/transaction
display, node-status banner, validation, error formatting) and removes
duplicated snippets that previously lived in individual pages.
"""

from __future__ import annotations

import re
from typing import Optional

import streamlit as st

_LABEL_RE = re.compile(r"^[a-zA-Z0-9._-]+$")


def page_header(title: str, description: str = "") -> None:
    st.title(title)
    if description:
        st.caption(description)


def section(title: str, help_text: str = "") -> None:
    st.subheader(title)
    if help_text:
        st.caption(help_text)


def validate_label(value: str, field: str) -> Optional[str]:
    """Return an error message if *value* is not a safe file-name label."""
    s = (value or "").strip()
    if not s:
        return f"{field} cannot be empty."
    if not _LABEL_RE.fullmatch(s):
        return (
            f"{field}: use only letters, digits, dot, underscore and hyphen "
            "(no spaces or special characters)."
        )
    return None


def friendly_error(e: Exception) -> str:
    """Turn common low-level errors into actionable messages."""
    msg = str(e)
    if "execution reverted" in msg or "Internal error" in msg:
        return (
            "The blockchain rejected the request -- most likely the ID does "
            "not exist. Check the Dashboard for valid IDs."
        )
    if "Connection refused" in msg or "Failed to establish" in msg:
        return (
            "Cannot reach the blockchain node. Start it with `npx hardhat node` "
            "and deploy the contracts."
        )
    return msg


def short_hash(value: str, head: int = 10, tail: int = 6) -> str:
    """Abbreviate a long hash/address for compact display."""
    if not value:
        return ""
    v = value if value.startswith("0x") else value
    if len(v) <= head + tail + 3:
        return v
    return f"{v[:head]}…{v[-tail:]}"


def hash_field(label: str, value: str) -> None:
    st.text_input(label, value=value or "", disabled=True)


def node_status(bc, *, stop_on_error: bool = False) -> bool:
    """Render a connection banner for the blockchain node. Returns connected."""
    try:
        connected = bc.is_connected
    except Exception:
        connected = False
    if connected:
        st.success(f"Connected to node ({bc.address[:10]}…)")
    else:
        st.error("Cannot connect to the blockchain node. Is Hardhat running?")
        if stop_on_error:
            st.stop()
    return connected
