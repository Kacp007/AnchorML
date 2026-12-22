"""Inference -- send a query to AI and store the hash on-chain."""

import bootstrap  # noqa: F401  -- sets sys.path (anchor_ml + frontend)

import streamlit as st

from anchor_ml.core.config import Config
from anchor_ml.core.hashing import sha256_path
from anchor_ml.inference import InferenceService
from components.ui import (
    friendly_error,
    get_bc,
    hash_field,
    hub_repo_feedback,
    format_timestamp,
    model_picker,
    node_status,
    open_inspect,
    page_header,
    section,
    short_hash,
)
from components.wallet import (
    begin_wallet_transaction,
    complete_wallet_receipt,
    pending_wallet_operation,
    poll_wallet_transaction,
    wallet_transaction_pending,
)


@st.cache_data(ttl=120, show_spinner=False)
def _identify_local_model(artifact_name: str, fingerprint: tuple):  # noqa: ARG001
    """Hash a locally trained artifact and find its registration, if any.

    Doing this turns the model ID from an unverified claim into something the
    chain can confirm: the file about to answer the question either hashes to a
    registered model or it does not. *fingerprint* only participates in the
    cache key, so retraining under the same name invalidates the lookup.
    """
    digest = sha256_path(Config.CONTEXT.state.models.resolve(artifact_name))
    match = get_bc().find_model_by_hash(digest)
    if match is None:
        return digest, None, ""
    return digest, match.model_id, f"{match.model_name} v{match.model_version}"


def _submit_inference_record(result, model_id: int) -> None:
    """Ask MetaMask to sign the record for an answer that already exists.

    The transaction commits to the question and answer hashes, so it can only
    be built after the model has replied -- confirming it anchors the record,
    it does not authorise the query.
    """
    tx = get_bc().build_store_inference_transaction(
        int(model_id), result.input_hash, result.output_hash
    )
    st.session_state.pop("inference_record_error", None)
    begin_wallet_transaction(
        "store-inference",
        tx,
        label="Store inference hashes on-chain",
    )


def _artifact_fingerprint(artifact_name: str) -> tuple:
    """Cheap change detector for a model file or directory."""
    path = Config.CONTEXT.state.models.resolve(artifact_name)
    if path.is_dir():
        stats = sorted(
            (p.stat().st_mtime_ns, p.stat().st_size) for p in path.rglob("*") if p.is_file()
        )
        return tuple(stats)
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size)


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
        st.warning(
            f"No trained models found for {Config.PROFILE.display_name}. "
            "Train one first on the Train page."
        )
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
section(
    "Attribution",
    "An inference record stores three things: the hash of the question, the "
    "hash of the answer, and the ID of the model they are attributed to. The "
    "hashes are computed here, so they are always trustworthy. The model ID "
    "is a claim about which registered model produced the answer -- how far "
    "that claim can be checked depends on the backend.",
)

# When a locally trained artifact answers the question, its identity is not a
# claim: its bytes can be hashed and looked up in the registry.
suggested_model_id = None
if backend == "local" and local_model_path:
    try:
        artifact_hash, matched_id, matched_label = _identify_local_model(
            local_model_path, _artifact_fingerprint(local_model_path)
        )
        if matched_id is not None:
            suggested_model_id = matched_id
            st.success(
                f"Attribution verified: `{local_model_path}` is byte-identical "
                f"to registered model #{matched_id} ({matched_label}), which is "
                f"pre-selected below."
            )
        else:
            st.warning(
                f"`{local_model_path}` does not match any registered model "
                f"(SHA-256 `{artifact_hash[:16]}…`). It was either never "
                f"registered or has changed since. Whatever ID you pick below "
                f"will be an unverified claim."
            )
    except Exception as exc:
        st.caption(f"Could not check this artifact against the registry: {friendly_error(exc)}")
elif backend in ("huggingface", "openai"):
    st.info(
        "This backend runs a model hosted elsewhere, so nothing about it can "
        "be hashed and matched against the registry. Pick the model you are "
        "attributing the answer to; verification will later prove the question "
        "and answer are unaltered, but not which model wrote them."
    )

picked = model_picker(
    bc,
    "On-chain model ID",
    preselect=suggested_model_id,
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

# The outcome of this is reported with the answer below, so the reply and the
# state of its on-chain record are always read together.
inference_tx = poll_wallet_transaction("store-inference")
if inference_tx.status == "error":
    st.session_state["inference_record_error"] = inference_tx.error
elif inference_tx.status == "success":
    try:
        complete_wallet_receipt(inference_tx.tx_hash, key="store-inference")
        result = st.session_state.get("last_inference_result")
        if result:
            st.session_state.pop("inference_record_error", None)
            result.tx_hash = inference_tx.tx_hash
            result.record_id = bc.record_id_from_last_receipt()
            # Inspect pre-fills its inference form from the most recent record.
            st.session_state["last_inference"] = {
                "record_id": result.record_id,
                "question": result.question,
                "answer": result.answer,
            }
        st.rerun()
    except Exception as exc:
        st.error(friendly_error(exc))

st.caption(
    "The model answers first, then MetaMask asks you to sign the record of "
    "that answer -- the transaction contains the question and answer hashes, "
    "so it cannot be built before the model has replied."
)
_pending_wallet = pending_wallet_operation()
if st.button(
    "Send",
    type="primary",
    disabled=bool(_pending_wallet),
) and query.strip():
    if backend == "local" and not local_model_path:
        st.error("Select a trained model first.")
        st.stop()

    svc = InferenceService(blockchain_service=None)
    st.session_state.pop("last_inference_result", None)
    st.session_state.pop("inference_record_error", None)

    with st.status("Running inference…", expanded=True) as status:
        status.write("Loading model (first run may download weights)…")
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
        # Save before touching any widget: navigating away aborts the script at
        # the next UI call, and the answer would otherwise be lost.
        st.session_state["last_inference_result"] = result
        status.update(label="Inference complete", state="complete", expanded=False)

    try:
        _submit_inference_record(result, model_id)
    except Exception as exc:
        st.error(friendly_error(exc))

result = st.session_state.get("last_inference_result")
if result:
    st.subheader("Response")
    st.write(result.answer)

    col1, col2 = st.columns(2)
    with col1:
        hash_field("Input hash (salted SHA-256)", result.input_hash)
        hash_field("Output hash (salted SHA-256)", result.output_hash)
    with col2:
        hash_field("TX hash", result.tx_hash or "", tx=True)
        hash_field("Record ID", str(result.record_id or ""))
    with st.expander("Salts (kept off-chain)"):
        st.caption(
            "Each hash is SHA-256 of a random 32-byte salt followed by the text, "
            "so nobody can recover a short answer by hashing guesses. The salts "
            "are saved in this machine's salt store before the record is signed. "
            "Give them, with the texts, to whoever should verify this record."
        )
        hash_field("Input salt", result.input_salt)
        hash_field("Output salt", result.output_salt)

    if result.record_id:
        st.info(
            f"Saved as **Record ID {result.record_id}**. Open **Inspect** "
            "to confirm integrity against this model."
        )
        if st.button("Inspect this record", key="inference_inspect"):
            open_inspect(
                model_id=model_id,
                record_id=result.record_id,
                section="Inferences",
            )
    elif wallet_transaction_pending("store-inference"):
        st.info("Waiting for you to confirm the record in MetaMask.")
    else:
        rejected = st.session_state.get("inference_record_error")
        st.warning(
            "Not anchored on-chain: "
            + (
                f"MetaMask rejected the record ({rejected})."
                if rejected
                else "the record transaction has not been signed."
            )
            + " The answer above exists only in this browser session and "
            "cannot be verified later.",
            icon="⚠️",
        )
        if st.button("Sign the record now", type="primary"):
            try:
                _submit_inference_record(result, model_id)
            except Exception as exc:
                st.error(friendly_error(exc))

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
        st.dataframe(rows)
except Exception as e:
    st.caption(friendly_error(e))
