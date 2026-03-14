"""Inference -- send a query to AI and store the hash on-chain."""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "backend"))

import streamlit as st
from blockchain_service import BlockchainService
from inference_service import InferenceService

st.set_page_config(page_title="AI Inference", layout="wide")
st.title("AI Inference")

st.markdown(
    "Send a question to the AI model. The query and response hashes are "
    "recorded on the blockchain so the answer can be verified later."
)

backend = st.selectbox("Inference Backend", ["huggingface", "openai"])
model_id = st.text_input("Model ID (on-chain label)", value="local-hf")
query = st.text_area("Your question", placeholder="Czy mogę dostać kredyt?")

if st.button("Send", type="primary") and query.strip():
    try:
        bc = BlockchainService()
        svc = InferenceService(blockchain_service=bc)
    except Exception as e:
        st.error(f"Service init failed: {e}")
        st.stop()

    with st.spinner("Running inference and storing on-chain..."):
        result = svc.run(
            query.strip(),
            model_id=model_id,
            backend=backend,
            store_on_chain=True,
        )

    st.subheader("Response")
    st.write(result.answer)

    col1, col2 = st.columns(2)
    with col1:
        st.text_input("Input Hash (SHA-256)", value=result.input_hash, disabled=True)
        st.text_input("Output Hash (SHA-256)", value=result.output_hash, disabled=True)
    with col2:
        st.text_input("TX Hash", value=result.tx_hash or "", disabled=True)
        st.text_input("Record ID", value=str(result.record_id or ""), disabled=True)

    st.info(
        f"Save the **Record ID {result.record_id}** to verify this answer later "
        f"on the Verify page."
    )

# ---- History ----
st.divider()
st.subheader("Inference History")
try:
    bc = BlockchainService()
    count = bc.get_inference_count()
    if count == 0:
        st.caption("No records yet.")
    else:
        recent = list(range(max(1, count - 19), count + 1))
        rows = []
        for rid in reversed(recent):
            r = bc.get_inference(rid)
            rows.append({
                "ID": r.record_id,
                "Model": r.model_id,
                "Input Hash": r.input_hash[:24] + "...",
                "Output Hash": r.output_hash[:24] + "...",
                "Time": datetime.utcfromtimestamp(r.timestamp).strftime(
                    "%Y-%m-%d %H:%M"
                ),
            })
        st.dataframe(rows, use_container_width=True)
except Exception:
    st.caption("Connect to blockchain to see history.")
