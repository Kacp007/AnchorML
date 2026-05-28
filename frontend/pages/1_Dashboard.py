"""Dashboard -- high-level overview of on-chain data."""

import sys
from datetime import datetime
from pathlib import Path

_FRONTEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_FRONTEND_DIR.parent / "backend"))
sys.path.insert(0, str(_FRONTEND_DIR))

import streamlit as st

from blockchain_service import BlockchainService
from components.ui import node_status, page_header, section, short_hash

page_header("Dashboard", "Live overview of everything recorded on-chain.")


@st.cache_resource
def get_bc():
    return BlockchainService()


try:
    bc = get_bc()
except Exception:
    st.error("Cannot initialise the blockchain service. Is the node running and deployed?")
    st.stop()

if not node_status(bc):
    st.stop()

model_count = bc.get_model_count()
audit_count = bc.get_audit_count()
inference_count = bc.get_inference_count()

col1, col2, col3 = st.columns(3)
col1.metric("Registered Models", model_count)
col2.metric("Audit Records", audit_count)
col3.metric("Inference Records", inference_count)

if model_count > 0:
    section("Registered Models")
    rows = []
    for mid in range(1, model_count + 1):
        m = bc.get_model(mid)
        rows.append({
            "ID": m.model_id,
            "Name": m.model_name,
            "Version": m.model_version,
            "Type": m.model_type,
            "Accuracy": f"{m.accuracy / 100:.2f}%",
            "Provenance": short_hash(m.provenance_hash),
            "Owner": short_hash(m.owner),
            "Registered": datetime.utcfromtimestamp(m.timestamp).strftime("%Y-%m-%d %H:%M"),
            "Active": m.is_active,
        })
    st.dataframe(rows, use_container_width=True)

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
            "Time": datetime.utcfromtimestamp(r.timestamp).strftime("%Y-%m-%d %H:%M"),
        })
    st.dataframe(rows, use_container_width=True)
