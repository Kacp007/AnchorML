"""Blockchain -- scrollable visualisation of the actual block chain + records."""

import sys
from datetime import datetime
from pathlib import Path

_FRONTEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_FRONTEND_DIR.parent / "backend"))
sys.path.insert(0, str(_FRONTEND_DIR))

import streamlit as st

from blockchain_service import BlockchainService
from components.ui import friendly_error, node_status, page_header, short_hash

page_header(
    "Blockchain explorer",
    "A live, scrollable view of the local chain. Each card is a block linked "
    "to its parent by hash; blocks that contain audit transactions are "
    "annotated with the model / inference / audit records they wrote.",
)

try:
    bc = BlockchainService()
except Exception as e:
    st.error(friendly_error(e))
    st.stop()

if not node_status(bc):
    st.stop()

latest = bc.get_latest_block_number()

col1, col2 = st.columns([3, 1])
with col1:
    window = st.slider(
        "Blocks to display (most recent)", min_value=5,
        max_value=max(5, min(latest + 1, 200)), value=min(25, latest + 1), step=5,
    )
with col2:
    only_records = st.checkbox("Only blocks with records", value=False)

from_block = max(0, latest - window + 1)

with st.spinner("Decoding chain events…"):
    events_by_block = bc.collect_chain_events(from_block, latest)

st.caption(
    f"Chain height: {latest} · showing blocks {from_block}–{latest} · "
    f"{sum(len(v) for v in events_by_block.values())} audit records in range"
)

_KIND_ICON = {"model": "MODEL", "inference": "INFERENCE", "audit": "AUDIT"}

# Newest block first so the page reads top-to-bottom like a feed.
rendered = 0
for block_num in range(latest, from_block - 1, -1):
    records = events_by_block.get(block_num, [])
    if only_records and not records:
        continue

    try:
        block = bc.get_block(block_num)
    except Exception:
        continue

    ts = block.get("timestamp", 0)
    when = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "-"
    block_hash = block.get("hash")
    parent_hash = block.get("parentHash")
    block_hash = block_hash.hex() if hasattr(block_hash, "hex") else str(block_hash)
    parent_hash = parent_hash.hex() if hasattr(parent_hash, "hex") else str(parent_hash)
    n_tx = len(block.get("transactions", []))

    border = "🟢" if records else "⚪"
    with st.container(border=True):
        head, meta = st.columns([2, 3])
        with head:
            st.markdown(f"### {border} Block #{block_num}")
            st.caption(when)
        with meta:
            st.text(f"hash   {short_hash(block_hash, 16, 8)}")
            st.text(f"parent {short_hash(parent_hash, 16, 8)}")
            st.text(f"transactions: {n_tx}")

        if records:
            for rec in records:
                tag = _KIND_ICON.get(rec["kind"], rec["kind"].upper())
                st.markdown(f"**[{tag}]** {rec['label']}")
                with st.expander("Details", expanded=False):
                    st.text(f"tx: {rec['tx_hash']}")
                    st.json(rec["args"])

    if block_num > from_block:
        st.markdown(
            "<div style='text-align:center; opacity:0.5; margin:-6px 0;'>↑ links to parent ↑</div>",
            unsafe_allow_html=True,
        )

    rendered += 1

if rendered == 0:
    st.info("No blocks to display for the current filter.")
