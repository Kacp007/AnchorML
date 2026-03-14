"""Verify -- check inference and model integrity against blockchain records."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "backend"))

import streamlit as st
from blockchain_service import BlockchainService
from hash_calculator import HashCalculator
from inference_service import InferenceService

st.set_page_config(page_title="Verify", layout="wide")
st.title("Verification")

tab1, tab2 = st.tabs(["Verify Inference Record", "Verify Model Hash"])

# ---- Tab 1: Inference verification ----
with tab1:
    st.markdown(
        "Re-calculate hashes from the original query and answer, then compare "
        "against the on-chain record."
    )
    record_id = st.number_input("Record ID", min_value=1, step=1, key="inf_rid")
    original_query = st.text_area("Original Query", key="inf_q")
    original_answer = st.text_area("Original Answer", key="inf_a")

    if st.button("Verify Inference", type="primary"):
        if not original_query.strip() or not original_answer.strip():
            st.warning("Please provide both the original query and answer.")
        else:
            try:
                bc = BlockchainService()
                svc = InferenceService(blockchain_service=bc)
                ok = svc.verify(record_id, original_query.strip(), original_answer.strip())

                if ok:
                    st.success(
                        "VERIFIED -- the hashes match the on-chain record. "
                        "The response has not been tampered with."
                    )
                else:
                    st.error(
                        "FAILED -- the hashes do NOT match the on-chain record. "
                        "The data may have been altered."
                    )

                hc = HashCalculator()
                with st.expander("Hash details"):
                    ih = hc.compute_sha256_from_bytes(original_query.strip().encode())
                    oh = hc.compute_sha256_from_bytes(original_answer.strip().encode())
                    r = bc.get_inference(record_id)
                    st.code(
                        f"Computed input hash:  {ih}\n"
                        f"On-chain input hash:  {r.input_hash}\n\n"
                        f"Computed output hash: {oh}\n"
                        f"On-chain output hash: {r.output_hash}"
                    )
            except Exception as e:
                st.error(f"Verification error: {e}")

# ---- Tab 2: Model hash verification ----
with tab2:
    st.markdown("Verify that a model file's hash matches the value stored on-chain.")
    model_id = st.number_input("Model ID", min_value=1, step=1, key="mod_id")
    model_hash = st.text_input(
        "Model SHA-256 Hash",
        placeholder="paste the 64-char hex hash here",
    )

    if st.button("Verify Model", type="primary"):
        if not model_hash.strip():
            st.warning("Please provide the model hash.")
        else:
            try:
                bc = BlockchainService()
                ok = bc.verify_model_hash(model_id, model_hash.strip())
                if ok:
                    st.success("VERIFIED -- the model hash matches the on-chain record.")
                else:
                    st.error("FAILED -- hash mismatch.")
            except Exception as e:
                st.error(f"Verification error: {e}")
