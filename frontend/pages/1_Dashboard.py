"""Dashboard -- high-level overview of on-chain data."""

import bootstrap  # noqa: F401  -- sets sys.path (anchor_ml + frontend)

import streamlit as st

from anchor_ml.core.config import Config
from components.ui import (
    enumerate_models,
    format_accuracy,
    format_timestamp,
    friendly_error,
    get_bc,
    model_picker,
    node_status,
    open_inspect,
    page_header,
    section,
    short_hash,
)

page_header("Dashboard", "Live overview of everything recorded on-chain.")

try:
    bc = get_bc()
except Exception as exc:
    st.error(f"Cannot initialise the blockchain service. {friendly_error(exc)}")
    st.stop()

if not node_status(bc):
    st.stop()

try:
    model_count = bc.get_model_count()
    audit_count = bc.get_audit_count()
    inference_count = bc.get_inference_count()
except Exception:
    st.error(
        "The node is running but the contracts could not be read. Deploy them "
        f"with `{Config.PROFILE.deploy_command}`."
    )
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Registered Models", model_count)
col2.metric("Audit Records", audit_count)
col3.metric("Inference Records", inference_count)

if model_count == 0 and inference_count == 0 and audit_count == 0:
    st.info(
        "Nothing recorded on-chain yet. Head to the **Train model** page to "
        "train and register your first model, then **Inspect** to verify it."
    )

if model_count > 0:
    section("Registered Models")
    show_bench = st.checkbox("Include benchmark scratch records", value=False)
    rows = []
    for _, m in enumerate_models(bc, include_benchmarks=show_bench):
        rows.append({
            "ID": m.model_id,
            "Name": m.model_name,
            "Version": m.model_version,
            "Type": m.model_type,
            "Accuracy": format_accuracy(m.accuracy),
            "Provenance": short_hash(m.provenance_hash),
            "Owner": short_hash(m.owner),
            "Registered": format_timestamp(m.timestamp),
            "Active": m.is_active,
        })
    if rows:
        st.dataframe(rows, hide_index=True)
        picked = model_picker(
            bc, label="Open a model in Inspect", key="dash_inspect_pick"
        )
        if picked and st.button("Inspect selected model", key="dash_inspect_go"):
            open_inspect(model_id=picked)
    else:
        st.caption("Only benchmark scratch records present. Tick the box above to show them.")

if inference_count > 0:
    section("Recent Inference Records")
    recent = list(range(max(1, inference_count - 9), inference_count + 1))
    rows = []
    for rid in reversed(recent):
        r = bc.get_inference(rid)
        rows.append({
            "ID": r.record_id,
            "Model": r.model_id,
            "User": short_hash(r.user),
            "Input Hash": short_hash(r.input_hash, 18, 4),
            "Output Hash": short_hash(r.output_hash, 18, 4),
            "Time": format_timestamp(r.timestamp),
        })
    st.dataframe(rows, hide_index=True)
    latest = rows[0]["ID"] if rows else None
    if latest and st.button(
        f"Inspect latest inference (record #{latest})",
        key="dash_inspect_inference",
    ):
        open_inspect(
            model_id=rows[0]["Model"],
            record_id=latest,
            section="Inferences",
        )
