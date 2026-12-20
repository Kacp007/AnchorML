"""
Shared Streamlit UI helpers.

Centralising these keeps the pages consistent (headers, hash/transaction
display, node-status banner, validation, error formatting) and removes
duplicated snippets that previously lived in individual pages.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import streamlit as st

from anchor_ml.core.formatting import (  # noqa: F401 -- re-exported for pages
    format_accuracy,
    format_duration_ms,
    format_timestamp,
)

INSPECT_PAGE = Path(__file__).resolve().parent.parent / "pages" / "4_Inspect.py"
INSPECT_PENDING_KEY = "inspect_pending"
INSPECT_MODEL_KEY = "inspect_model_id"
INSPECT_RECORD_KEY = "inspect_record_id"

_LABEL_RE = re.compile(r"^[a-zA-Z0-9._-]+$")


def open_inspect(
    *,
    model_id: Optional[int] = None,
    record_id: Optional[int] = None,
    section: Optional[str] = None,
    query_hash: Optional[str] = None,
) -> None:
    """Jump to Inspect with a model (and optional inference record) selected."""
    st.session_state[INSPECT_PENDING_KEY] = {
        "model_id": int(model_id) if model_id is not None else None,
        "record_id": int(record_id) if record_id is not None else None,
        "section": section,
        "query_hash": (query_hash or "").strip() or None,
    }
    st.switch_page(str(INSPECT_PAGE))


def page_header(title: str, description: str = "") -> None:
    st.title(title)
    if description:
        st.caption(description)


def persistent_tabs(key: str, labels: Sequence[str]) -> str:
    """Tab-like selector whose choice survives a rerun.

    ``st.tabs`` keeps its active tab only in the browser, so any ``st.rerun``
    -- which every MetaMask confirmation triggers -- silently drops the user
    back to the first tab. Backing the choice with a widget key keeps them
    where they were.
    """
    labels = list(labels)
    last_key = f"{key}__selected"
    choice = st.segmented_control(
        "View",
        labels,
        key=key,
        default=st.session_state.get(last_key, labels[0]),
        label_visibility="collapsed",
    )
    # A segmented control can be deselected; keep showing the last real choice.
    if choice is None:
        choice = st.session_state.get(last_key, labels[0])
    st.session_state[last_key] = choice
    return choice


def copyable_fields(values: Mapping[str, Any]) -> None:
    """Render a mapping as labelled values that copy cleanly.

    ``st.json`` renders strings with their JSON quotes, so copying a hash out
    of it drags the quotes along. ``st.code`` copies exactly what is shown.
    """
    for name, value in values.items():
        st.caption(name)
        if isinstance(value, (dict, list, tuple)):
            st.json(value)
        else:
            text = str(value)
            st.code(text if text else "—", language=None)


# ----------------------------------------------------------------------
# Shared blockchain accessor + formatters (single source for every page)
# ----------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _get_bc_for_wallet(wallet):
    """Create one cached service per wallet identity."""
    from anchor_ml.chain import BlockchainService

    return BlockchainService(wallet=wallet)


def get_active_wallet():
    """Return the authenticated external wallet identity."""
    from components.wallet import get_auth_context

    return get_auth_context().wallet


def get_bc(wallet=None):
    """Return a cached service for the selected wallet.

    Callers depend on ``WalletIdentity``, not on how the account was obtained.
    MetaMask supplies an address-only identity; all state-changing operations
    must therefore use the browser transaction bridge rather than a private key.
    """
    return _get_bc_for_wallet(wallet or get_active_wallet())


def server_signing_allowed() -> bool:
    """Whether the UI may sign with the server's operator key.

    Only on the local dev chain. On a public network the operator key holds
    real (testnet) ETH and ``msg.sender`` would not be the signed-in wallet,
    so the UI never builds that signer there.
    """
    from anchor_ml.core.config import Config

    return not Config.IS_PUBLIC_NETWORK


@st.cache_resource(show_spinner=False)
def get_operator_bc():
    """Local operator signer (Anvil account #0) for the UI benchmark only."""
    from anchor_ml.chain import BlockchainService

    if not server_signing_allowed():
        raise RuntimeError("Server-side signing is disabled on public networks.")
    return BlockchainService()


@st.cache_data(ttl=30, show_spinner=False)
def _fetch_all_models(model_count: int):
    """Read every model once, cached and keyed by the on-chain count.

    Avoids re-scanning the whole registry on every Streamlit rerun; the cache
    naturally refreshes when a new model is registered (the count changes).
    """
    bc = get_bc()
    out = []
    for mid in range(1, model_count + 1):
        try:
            out.append((mid, bc.get_model(mid)))
        except Exception:
            continue
    return out


def enumerate_models(bc, include_benchmarks: bool = False):
    """Return ``[(model_id, ModelRecord), ...]`` for every registered model.

    Benchmark scratch records (``model_type == "benchmark"``) are skipped by
    default so they do not clutter pickers and dashboards.
    """
    try:
        count = bc.get_model_count()
    except Exception:
        return []
    return [
        (mid, m)
        for mid, m in _fetch_all_models(count)
        if include_benchmarks or (m.model_type or "").lower() != "benchmark"
    ]


def model_picker(
    bc,
    label: str = "On-chain model ID",
    *,
    key=None,
    help=None,
    preselect: Optional[int] = None,
):
    """Render a selectbox of registered (non-benchmark) models; return its id.

    *preselect* highlights a specific model id when the caller already knows
    which one is correct. Returns ``None`` when there are no models to choose
    from (caller decides the fallback, e.g. a manual number input).
    """
    options = {
        f"{mid}: {m.model_name} v{m.model_version}": mid
        for mid, m in enumerate_models(bc)
    }
    if not options:
        return None
    labels = list(options)
    index = 0
    if preselect is not None:
        for position, name in enumerate(labels):
            if options[name] == preselect:
                index = position
                break
    choice = st.selectbox(label, labels, index=index, key=key, help=help)
    return options[choice]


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


@st.cache_data(ttl=300, show_spinner=False)
def _cached_hub_check(repo_id: str, repo_type: str) -> tuple[bool, str]:
    """Cache Hub existence lookups for 5 min to avoid repeated network calls."""
    from anchor_ml.training.hub import check_repo

    return check_repo(repo_id, repo_type)


@st.cache_data(ttl=300, show_spinner=False)
def dataset_columns(repo_id: str) -> tuple[list[str], str]:
    """Cached column-name lookup for a Hub dataset. Returns ``(columns, note)``."""
    from anchor_ml.training.hub import list_dataset_columns

    return list_dataset_columns(repo_id.strip())


def hub_repo_feedback(repo_id: str, repo_type: str = "model") -> bool:
    """Render inline green/red feedback for a Hub id. Returns True if it exists.

    Validates reactively (Streamlit commits text inputs on Enter/blur), per
    NN/g inline-validation guidance, so users learn about typos before training.
    """
    if not (repo_id or "").strip():
        return False
    ok, message = _cached_hub_check(repo_id.strip(), repo_type)
    if ok:
        st.caption(f":green[OK] {message}")
    else:
        st.caption(f":red[X] {message}")
    return ok


@st.cache_data(ttl=3600, show_spinner=False)
def has_gpu() -> bool:
    """Cached check for a CUDA GPU (used to warn about slow CPU training)."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def friendly_error(e: object) -> str:
    """Turn common low-level errors into actionable, secret-free messages.

    Everything returned here is shown to the user, so it always passes
    through the context's redaction (RPC URL keys, private keys, API keys).
    """
    from anchor_ml.core.config import Config
    from anchor_ml.core.context import DeploymentError

    msg = Config.redact(e)
    if "AccessControlUnauthorizedAccount" in msg or "AuditorRoleRequired" in msg:
        return (
            "The active wallet does not have the required on-chain role. "
            "Use the Access control page to grant it from the Admin wallet."
        )
    if isinstance(e, DeploymentError):
        return msg
    if "would revert" in msg:
        return f"The blockchain would reject this transaction, so it was not sent. {msg}"
    if "execution reverted" in msg or "Internal error" in msg:
        return (
            "The blockchain rejected the request -- most likely the ID does "
            "not exist. Check the Dashboard for valid IDs."
        )
    if "Connection refused" in msg or "Failed to establish" in msg:
        return f"Cannot reach the blockchain node. {node_start_hint()}"
    return msg


def node_start_hint() -> str:
    """How to bring up / reach the node for the active network."""
    from anchor_ml.core.config import Config

    if Config.IS_PUBLIC_NETWORK:
        return (
            f"Check `{Config.PROFILE.rpc_env}` in .env and that the contracts "
            f"are deployed (`{Config.PROFILE.deploy_command}`)."
        )
    return (
        "Start it with `docker compose up -d anvil` and deploy the contracts "
        f"(`{Config.PROFILE.deploy_command}`)."
    )


def short_hash(value: str, head: int = 10, tail: int = 6) -> str:
    """Abbreviate a long hash/address for compact display."""
    if not value:
        return ""
    if len(value) <= head + tail + 3:
        return value
    return f"{value[:head]}…{value[-tail:]}"


def explorer_tx_url(tx_hash: Optional[str]) -> Optional[str]:
    """Block-explorer URL for *tx_hash* on the active network, if it has one."""
    from anchor_ml.core.config import Config

    return Config.PROFILE.explorer_tx_url(tx_hash or "")


def explorer_link_md(tx_hash: Optional[str]) -> str:
    """Markdown link to the explorer, or an empty string on the local chain."""
    url = explorer_tx_url(tx_hash)
    return f"[view on explorer]({url})" if url else ""


def hash_field(label: str, value: str, *, tx: bool = False) -> None:
    """Show a labelled, copyable hash/value (st.code has a built-in copy button).

    With ``tx=True`` the value is a transaction hash and gets an explorer link
    on public networks.
    """
    st.caption(label)
    st.code(value or "—", language=None)
    if tx and value:
        link = explorer_link_md(value)
        if link:
            st.markdown(link)


def _format_param_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def param_comparison(rows: Iterable, left_label: str, right_label: str) -> int:
    """Render a parameter diff table and return how many entries differ."""
    rows = list(rows)
    if not rows:
        st.caption("No training parameters are available to compare.")
        return 0

    status_text = {
        "match": "same",
        "changed": "DIFFERENT",
        "only-left": f"only in {left_label.lower()}",
        "only-right": f"only in {right_label.lower()}",
    }
    table = [
        {
            "Parameter": row.name,
            left_label: _format_param_value(row.left),
            right_label: _format_param_value(row.right),
            "Comparison": status_text.get(row.status, row.status),
        }
        for row in rows
    ]
    differing = sum(1 for row in rows if not row.matches)
    if differing:
        st.warning(
            f"{differing} of {len(rows)} parameters differ between "
            f"{left_label.lower()} and {right_label.lower()}."
        )
    else:
        st.success(
            f"All {len(rows)} training parameters are identical in "
            f"{left_label.lower()} and {right_label.lower()}."
        )
    st.dataframe(table, hide_index=True)
    return differing


def sidebar_status() -> None:
    """Render a persistent node/account/contract summary in the sidebar.

    Rendered once from ``app.py`` so every page shares the same status block
    instead of each re-checking the connection in its body.
    """
    with st.sidebar:
        st.markdown("### Node status")
        try:
            bc = get_bc()
            connected = bc.is_connected
        except Exception as exc:
            st.error("Unavailable")
            st.caption(friendly_error(exc))
            return

        if not connected:
            st.error("Disconnected")
            st.caption(node_start_hint())
            return

        from anchor_ml.core.config import Config

        st.success(f"Connected · {Config.PROFILE.display_name}")
        st.caption(f"Account `{short_hash(bc.address, 8, 6)}`")
        try:
            counts = (
                bc.get_model_count(),
                bc.get_inference_count(),
                bc.get_audit_count(),
            )
            st.caption(
                f"Models {counts[0]} · Inferences {counts[1]} · Audits {counts[2]}"
            )
        except Exception:
            st.caption("Contracts not deployed yet.")


def node_status(bc) -> bool:
    """Gate a page on node connectivity. Returns whether it is connected.

    Only renders on failure -- the live "Connected" state is shown once in the
    sidebar (see :func:`sidebar_status`) to avoid a banner on every page.
    """
    try:
        connected = bc.is_connected
    except Exception:
        connected = False
    if not connected:
        st.error(f"Cannot connect to the blockchain node. {node_start_hint()}")
    return connected
