"""Dashboard -- high-level overview of on-chain data."""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "backend"))

import streamlit as st
from blockchain_service import BlockchainService

st.set_page_config(page_title="Dashboard", layout="wide")
st.title("Dashboard")


@st.cache_resource
def get_bc():
    return BlockchainService()


try:
    bc = get_bc()
    connected = bc.is_connected
except Exception:
    connected = False

if not connected:
    st.error("Cannot connect to the blockchain node. Is Hardhat running?")
    st.stop()

st.success("Connected to blockchain node")

# ---- Metrics ----
col1, col2, col3 = st.columns(3)

model_count = bc.get_model_count()
audit_count = bc.get_audit_count()
inference_count = bc.get_inference_count()

col1.metric("Registered Models", model_count)
col2.metric("Audit Records", audit_count)
col3.metric("Inference Records", inference_count)

# ---- Recent models ----
if model_count > 0:
    st.subheader("Registered Models")
    rows = []
    for mid in range(1, model_count + 1):
        m = bc.get_model(mid)
        rows.append({
            "ID": m.model_id,
            "Name": m.model_name,
            "Version": m.model_version,
            "Type": m.model_type,
            "Accuracy": f"{m.accuracy / 100:.2f}%",
            "Owner": m.owner[:12] + "...",
            "Registered": datetime.utcfromtimestamp(m.timestamp).strftime("%Y-%m-%d %H:%M"),
            "Active": m.is_active,
        })
    st.dataframe(rows, use_container_width=True)

# ---- Recent inference records ----
if inference_count > 0:
    st.subheader("Recent Inference Records")
    recent = list(range(max(1, inference_count - 9), inference_count + 1))
    rows = []
    for rid in reversed(recent):
        r = bc.get_inference(rid)
        rows.append({
            "ID": r.record_id,
            "Model": r.model_id,
            "User": r.user[:12] + "...",
            "Input Hash": r.input_hash[:20] + "...",
            "Output Hash": r.output_hash[:20] + "...",
            "Time": datetime.utcfromtimestamp(r.timestamp).strftime("%Y-%m-%d %H:%M"),
        })
    st.dataframe(rows, use_container_width=True)
