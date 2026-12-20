"""Blockchain -- scrollable visualisation of the actual block chain + records."""

import bootstrap  # noqa: F401  -- sets sys.path (anchor_ml + frontend)

import streamlit as st

from anchor_ml.core.config import Config

from components.ui import (
    copyable_fields,
    explorer_link_md,
    format_timestamp,
    friendly_error,
    get_bc,
    node_status,
    open_inspect,
    page_header,
    short_hash,
)

page_header(
    "Blockchain explorer",
    f"A live, scrollable view of {Config.PROFILE.display_name} "
    f"({Config.PROFILE.layer}, chain {Config.CHAIN_ID}). Each card is a block linked "
    "to its parent by hash; blocks that contain audit transactions are "
    "annotated with the model / inference / audit records they wrote.",
)

try:
    bc = get_bc()
except Exception as e:
    st.error(friendly_error(e))
    st.stop()

if not node_status(bc):
    st.stop()

latest = bc.get_latest_block_number()
# Nothing below the deployment block can hold an audit record.
first_block = min(bc.deployment.deploy_block, latest)
n_blocks = latest - first_block + 1
# On a public chain every header is an RPC call against a rate-limited
# provider, so only blocks that carry records are fetched there.
public = Config.IS_PUBLIC_NETWORK

col1, col2 = st.columns([3, 1])
with col1:
    if n_blocks <= 5:
        # Too few blocks for a meaningful slider (min would equal max and crash).
        window = n_blocks
        st.caption(f"Showing all {n_blocks} block(s) since the deployment.")
    else:
        # Events come from chunked eth_getLogs, so a public chain can afford a
        # wide window.
        slider_max = min(n_blocks, 5000 if public else 200)
        window = st.slider(
            "Blocks to scan (most recent)",
            min_value=5,
            max_value=slider_max,
            value=min(25 if not public else 1000, slider_max),
            step=5,
        )
with col2:
    if public:
        only_records = True
        st.caption("Public network: only blocks with records are shown.")
    else:
        only_records = st.checkbox("Only blocks with records", value=False)

_KIND_ICON = {"model": "🧠 MODEL", "inference": "💬 INFERENCE", "batch": "🌳 BATCH",
              "audit": "🛡 AUDIT"}

kinds = st.multiselect(
    "Event types to show",
    options=list(_KIND_ICON.keys()),
    default=list(_KIND_ICON.keys()),
    format_func=lambda k: k.capitalize(),
    help="Filter which kinds of audit events are annotated on the blocks "
    "(training/model registrations, inference records, batch roots, audits).",
)
kinds = set(kinds)

from_block = max(first_block, latest - window + 1)

with st.spinner("Decoding chain events…"):
    events = bc.collect_chain_events(from_block, latest)

if events.failed_ranges:
    ranges = ", ".join(f"{a}–{b}" for a, b in events.failed_ranges)
    st.warning(
        f"Events in blocks {ranges} could not be fetched (the RPC refused or "
        "timed out after retries). Records in those blocks are **unknown**, "
        "not absent. Narrow the window or try again later."
    )

# Apply the kind filter to the decoded events.
events_by_block = {
    blk: [r for r in recs if r["kind"] in kinds]
    for blk, recs in events.by_block.items()
}
events_by_block = {blk: recs for blk, recs in events_by_block.items() if recs}

st.caption(
    f"Chain height: {latest} · scanning blocks {from_block}–{latest} "
    f"(deployed at {bc.deployment.deploy_block}) · "
    f"{sum(len(v) for v in events_by_block.values())} audit records in range"
)

# Newest block first so the page reads top-to-bottom like a feed.
if only_records:
    block_numbers = sorted(events_by_block, reverse=True)
else:
    block_numbers = list(range(latest, from_block - 1, -1))

rendered = 0
for position, block_num in enumerate(block_numbers):
    records = events_by_block.get(block_num, [])

    try:
        block = bc.get_block(block_num)
    except Exception:
        continue

    ts = block.get("timestamp", 0)
    when = format_timestamp(ts, "%Y-%m-%d %H:%M:%S")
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
                args = rec.get("args") or {}
                inspect_key = f"inspect_{rec['kind']}_{block_num}_{rec['tx_hash'][-12:]}"
                if rec["kind"] == "model" and args.get("modelId") is not None:
                    if st.button("Inspect model", key=inspect_key):
                        open_inspect(model_id=int(args["modelId"]))
                elif rec["kind"] == "inference" and args.get("modelId") is not None:
                    if st.button("Inspect inference", key=inspect_key):
                        open_inspect(
                            model_id=int(args["modelId"]),
                            record_id=int(args["recordId"]) if args.get("recordId") is not None else None,
                            section="Inferences",
                        )
                elif rec["kind"] == "audit" and args.get("modelId") is not None:
                    if st.button("Inspect audited model", key=inspect_key):
                        open_inspect(model_id=int(args["modelId"]))
                with st.expander("Details", expanded=False):
                    link = explorer_link_md(rec["tx_hash"])
                    if link:
                        st.markdown(link)
                    copyable_fields({"tx": rec["tx_hash"], **args})

    # Consecutive blocks only: in records-only mode neighbours are not parents.
    if not only_records and position + 1 < len(block_numbers):
        st.markdown(
            "<div style='text-align:center; opacity:0.5; margin:-6px 0;'>↑ links to parent ↑</div>",
            unsafe_allow_html=True,
        )

    rendered += 1

if rendered == 0:
    st.info("No blocks to display for the current filter.")
