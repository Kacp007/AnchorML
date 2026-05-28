"""Inference -- send a query to AI and store the hash on-chain."""

import sys
from datetime import datetime
from pathlib import Path

_FRONTEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_FRONTEND_DIR.parent / "backend"))
sys.path.insert(0, str(_FRONTEND_DIR))

import streamlit as st
from blockchain_service import BlockchainService
from inference import InferenceService
from components.ui import friendly_error, hash_field, page_header, short_hash

page_header(
    "Inference",
    "Ask a question to the AI model. The answer and its cryptographic hashes "
    "are saved on the blockchain for future verification. The default Hugging "
    "Face model (FLAN-T5) works best with English questions; local trained "
    "models perform text classification.",
)

# ---- Backend selection ----
backend = st.selectbox(
    "Inference backend",
    ["huggingface", "local", "openai"],
    help=(
        "**Hugging Face** -- seq2seq model from HF Hub (default: FLAN-T5-small). "
        "First run downloads weights.  \n"
        "**Local** -- a model you trained on the Train page (sklearn or HF classification).  \n"
        "**OpenAI** -- ChatGPT API; requires `OPENAI_API_KEY` in environment."
    ),
)

# ---- Backend-specific options ----
hf_model_id = "google/flan-t5-small"
local_model_path = ""

if backend == "huggingface":
    hf_model_id = st.text_input(
        "Hugging Face model",
        value="google/flan-t5-small",
        help=(
            "Hub checkpoint for seq2seq generation. "
            "Examples: `google/flan-t5-small`, `google/flan-t5-base`."
        ),
    )
elif backend == "local":
    local_models = InferenceService.list_local_models()
    if not local_models:
        st.warning("No trained models found in `./models/`. Train one first on the Train page.")
    else:
        local_model_path = st.selectbox(
            "Trained model",
            local_models,
            help="Models saved by the Train page (`.joblib` = sklearn, directory = HF fine-tuned).",
        )

# ---- On-chain model ID ----
try:
    _bc_temp = BlockchainService()
    _model_count = _bc_temp.get_model_count()
except Exception:
    _model_count = 0

if _model_count > 0:
    _model_options = {}
    for mid in range(1, _model_count + 1):
        try:
            m = _bc_temp.get_model(mid)
            _model_options[f"{mid}: {m.model_name} v{m.model_version}"] = mid
        except Exception:
            _model_options[f"{mid}: (unknown)"] = mid
    selected_model_label = st.selectbox(
        "On-chain model ID",
        list(_model_options.keys()),
        help="Registered model whose ID will be stored with this inference record.",
    )
    model_id = _model_options[selected_model_label]
else:
    model_id = st.number_input(
        "On-chain model ID",
        min_value=1,
        value=1,
        step=1,
        help="No registered models found. Register one on the Train page first.",
    )

query = st.text_area("Your question", placeholder="Is this a positive review?")

if st.button("Send", type="primary") and query.strip():
    if backend == "local" and not local_model_path:
        st.error("Select a trained model first.")
        st.stop()

    try:
        bc = BlockchainService()
        svc = InferenceService(blockchain_service=bc)
    except Exception as e:
        st.error(f"Service init failed: {e}")
        st.stop()

    progress = st.progress(0)
    with st.status("Running inference…", expanded=True) as status:
        status.write("Loading model (first run may download weights)…")
        progress.progress(10)
        result = svc.run(
            query.strip(),
            model_id=int(model_id),
            backend=backend,
            store_on_chain=True,
            hf_model_id=hf_model_id,
            local_model_path=local_model_path,
        )
        progress.progress(85)
        status.write("Hashes computed and record stored on-chain.")
        progress.progress(100)
        status.update(label="Done", state="complete", expanded=False)

    st.subheader("Response")
    st.write(result.answer)

    col1, col2 = st.columns(2)
    with col1:
        hash_field("Input hash (SHA-256)", result.input_hash)
        hash_field("Output hash (SHA-256)", result.output_hash)
    with col2:
        hash_field("TX hash", result.tx_hash or "")
        hash_field("Record ID", str(result.record_id or ""))

    st.info(
        f"Save **Record ID {result.record_id}** -- you will need it on the "
        f"**Verify** page to confirm this answer has not been tampered with."
    )

# ---- History ----
st.divider()
st.subheader("Recent inference records")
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
                "Model ID": r.model_id,
                "Input hash": short_hash(r.input_hash, 20, 4),
                "Output hash": short_hash(r.output_hash, 20, 4),
                "Time": datetime.utcfromtimestamp(r.timestamp).strftime(
                    "%Y-%m-%d %H:%M"
                ),
            })
        st.dataframe(rows, use_container_width=True)
except Exception as e:
    st.caption(friendly_error(e))
