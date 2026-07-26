"""Inference -- send a query to AI and store the hash on-chain."""

import bootstrap  # noqa: F401  -- sets sys.path (backend + frontend)

import streamlit as st

from inference import InferenceService
from components.ui import (
    friendly_error,
    get_bc,
    hash_field,
    hub_repo_feedback,
    format_timestamp,
    model_picker,
    node_status,
    page_header,
    short_hash,
)
from components.wallet import begin_wallet_transaction, poll_wallet_transaction

page_header(
    "Inference",
    "Ask a question to the AI model. The answer and its cryptographic hashes "
    "are saved on the blockchain for future verification. The default Hugging "
    "Face model (FLAN-T5) works best with English questions; local trained "
    "models perform text classification.",
)

try:
    bc = get_bc()
except Exception as e:
    st.error(friendly_error(e))
    st.stop()

if not node_status(bc):
    st.stop()

# ---- Backend selection ----
backend = st.selectbox(
    "Inference backend",
    ["huggingface", "local", "openai"],
    help=(
        "**Hugging Face** -- seq2seq model from HF Hub (default: FLAN-T5-small). "
        "First run downloads weights.  \n"
        "**Local** -- a model you trained on the Train page (sklearn, HF "
        "classification, seq2seq, or causal-LM).  \n"
        "**OpenAI** -- ChatGPT API; requires `OPENAI_API_KEY` in environment."
    ),
)

# ---- Backend-specific options ----
hf_model_id = "google/flan-t5-small"
local_model_path = ""
openai_model = None

_OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo", "Custom…"]

if backend == "huggingface":
    hf_model_id = st.text_input(
        "Hugging Face model",
        value="google/flan-t5-small",
        help=(
            "Hub checkpoint for seq2seq generation. "
            "Examples: `google/flan-t5-small`, `google/flan-t5-base`."
        ),
    )
    hub_repo_feedback(hf_model_id, "model")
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
elif backend == "openai":
    _choice = st.selectbox(
        "OpenAI model",
        _OPENAI_MODELS,
        help="Which ChatGPT model answers the question. Requires OPENAI_API_KEY "
        "in the environment.",
    )
    if _choice == "Custom…":
        openai_model = st.text_input(
            "Custom OpenAI model id", value="",
            placeholder="e.g. gpt-4.1-mini",
            help="Any chat-completions model your API key can access.",
        )
    else:
        openai_model = _choice

# ---- On-chain model ID ----
st.caption(
    "The on-chain model ID below is an **audit tag** stored alongside the "
    "inference hashes. It records *which registered model you are attributing "
    "this query to* -- it is not used to compute the answer and (for OpenAI/HF "
    "Hub backends) is not checked against the model that actually ran. "
    "Verification proves the question/answer were not tampered with, not which "
    "model produced them."
)

picked = model_picker(
    bc,
    "On-chain model ID",
    help="Registered model whose ID will be stored with this inference record.",
)
if picked is None:
    model_id = st.number_input(
        "On-chain model ID",
        min_value=1,
        value=1,
        step=1,
        help="No registered models found. Register one on the Train page first.",
    )
else:
    model_id = picked

query = st.text_area("Your question", placeholder="Is this a positive review?")

inference_tx = poll_wallet_transaction("store-inference")
if inference_tx.status == "pending":
    st.info("Confirm storing the inference hashes in MetaMask.")
elif inference_tx.status == "error":
    st.error(f"Inference transaction rejected: {inference_tx.error}")
elif inference_tx.status == "success":
    try:
        receipt = bc.wait_for_transaction(inference_tx.tx_hash)
        result = st.session_state.get("last_inference_result")
        if result:
            result.tx_hash = inference_tx.tx_hash
            result.record_id = bc.record_id_from_last_receipt()
            st.session_state["last_inference"] = {
                "record_id": result.record_id,
                "question": result.question,
                "answer": result.answer,
            }
            st.session_state["last_inference_gas"] = receipt.gas_used
        st.rerun()
    except Exception as exc:
        st.error(friendly_error(exc))

if st.button("Send", type="primary") and query.strip():
    if backend == "local" and not local_model_path:
        st.error("Select a trained model first.")
        st.stop()

    svc = InferenceService(blockchain_service=None)

    progress = st.progress(0)
    with st.status("Running inference…", expanded=True) as status:
        status.write("Loading model (first run may download weights)…")
        progress.progress(10)
        try:
            result = svc.run(
                query.strip(),
                model_id=int(model_id),
                backend=backend,
                store_on_chain=False,
                hf_model_id=hf_model_id,
                local_model_path=local_model_path,
                openai_model=openai_model,
            )
        except Exception as e:
            status.update(label="Inference failed", state="error")
            st.error(friendly_error(e))
            st.stop()
        progress.progress(85)
        status.write("Hashes computed. Preparing MetaMask transaction…")
        progress.progress(100)
        status.update(label="Inference complete", state="complete", expanded=False)
    st.session_state["last_inference_result"] = result
    try:
        tx = bc.build_store_inference_transaction(
            int(model_id), result.input_hash, result.output_hash
        )
        begin_wallet_transaction("store-inference", tx)
    except Exception as exc:
        st.error(friendly_error(exc))

result = st.session_state.get("last_inference_result")
if result:
    st.subheader("Response")
    st.write(result.answer)

    col1, col2 = st.columns(2)
    with col1:
        hash_field("Input hash (SHA-256)", result.input_hash)
        hash_field("Output hash (SHA-256)", result.output_hash)
    with col2:
        hash_field("TX hash", result.tx_hash or "")
        hash_field("Record ID", str(result.record_id or ""))

    if result.record_id:
        st.info(
            f"Saved as **Record ID {result.record_id}**. Open the **Verify** "
            "page to confirm integrity."
        )
    else:
        st.warning("The AI result is ready, but its on-chain transaction is not complete.")

# ---- History ----
st.divider()
st.subheader("Recent inference records")
try:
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
                "Time": format_timestamp(r.timestamp),
            })
        st.dataframe(rows, use_container_width=True)
except Exception as e:
    st.caption(friendly_error(e))
