"""Verify -- check inference/model integrity and demonstrate tampering detection."""

from pathlib import Path

import bootstrap  # noqa: F401  -- sets sys.path (backend + frontend)

import streamlit as st

from core.config import Config
from core.hashing import normalize_hash, sha256_text
from inference import InferenceService
from provenance.manifest import read_manifest
from tampering import TamperingSimulator
from training.params_store import (
    diff_params,
    parse_onchain_params,
    read_params_snapshot,
)
from verification import recompute_artifact_hash
from components.audit import queue_automatic_audit, render_automatic_audit_status
from components.ui import (
    enumerate_models,
    friendly_error,
    get_bc,
    page_header,
    param_comparison,
    persistent_tabs,
)

_TABS = [
    "Verify inference record",
    "Verify model hash",
    "Verify artifact (local / Hub)",
    "Tampering demo",
]

# Results live in session state because recording an audit on-chain triggers a
# rerun; without this the outcome would vanish the moment MetaMask opens.
_INFERENCE_RESULT = "verify_result_inference"
_MODEL_HASH_RESULT = "verify_result_model_hash"
_ARTIFACT_RESULT = "verify_result_artifact"
_TAMPERING_RESULT = "verify_result_tampering"


# ======================================================================
# Shared rendering
# ======================================================================

def _verdict(passed: bool, ok_text: str, fail_text: str) -> None:
    (st.success if passed else st.error)(ok_text if passed else fail_text)


def _artifact_source(model) -> str:
    """Resolve where a registered model's bytes actually live.

    ``metadataURI`` points at the provenance manifest, which records the
    artifact location. Models registered before that split stored the artifact
    URI directly on-chain, so fall back to it.
    """
    manifest = read_manifest(model.metadata_uri)
    if manifest and manifest.get("artifact_uri"):
        return str(manifest["artifact_uri"])
    return model.metadata_uri


def _render_single_param_table(params: dict, caption: str) -> None:
    st.caption(caption)
    # Values are stringified: a column mixing ints, floats and text has no
    # Arrow type, and Streamlit would coerce it with a console warning.
    st.dataframe(
        [{"Parameter": k, "Value": str(v)} for k, v in sorted(params.items())],
        hide_index=True,
    )


def _render_parameter_comparison(model, artifact_hash: str) -> None:
    """Show the registered hyper-parameters next to the artifact's own record.

    The on-chain side is what was declared at registration. The local side is
    the snapshot written by the training run that produced the artifact with
    *artifact_hash* -- so when a hash check fails, this is what tells you which
    settings were changed.
    """
    st.markdown("**Training parameters**")
    registered = parse_onchain_params(model.training_params)
    snapshot = read_params_snapshot(artifact_hash) if artifact_hash else None
    local = (snapshot or {}).get("training_params")

    if not registered and not local:
        st.caption(
            "Neither the chain nor the local parameter store holds parameters "
            "for this model, so there is nothing to compare."
        )
        return

    if not local:
        st.info(
            "No local parameter snapshot matches that artifact hash, so only "
            "the values registered on-chain are shown. Every training run "
            "started here writes a snapshot to `training-params/`, keyed by "
            "the hash of the artifact it produced."
        )
        _render_single_param_table(registered, "Registered on-chain")
        return

    if not registered:
        _render_single_param_table(local, "From the local parameter snapshot")
        return

    param_comparison(
        diff_params(registered, local), "On-chain record", "Local artifact"
    )
    trained_at = snapshot.get("trained_at") or "unknown"
    st.caption(
        f"Local snapshot: `params_{normalize_hash(artifact_hash)[:16]}….json` · "
        f"trained {trained_at}"
    )


# ======================================================================
# Tab 1: Inference verification
# ======================================================================

def _render_inference_tab() -> None:
    st.markdown(
        "Re-compute SHA-256 hashes from the original question and answer, "
        "then compare them against the record stored on the blockchain."
    )

    last = st.session_state.get("last_inference", {})
    if last:
        st.caption("Pre-filled from your most recent inference on the Inference page.")

    record_id = st.number_input(
        "Record ID", min_value=1, step=1,
        value=int(last.get("record_id") or 1), key="inf_rid",
    )
    original_query = st.text_area(
        "Original question", value=last.get("question", ""), key="inf_q",
    )
    original_answer = st.text_area(
        "Original answer", value=last.get("answer", ""), key="inf_a",
    )

    if st.button("Verify inference", type="primary"):
        st.session_state.pop(_INFERENCE_RESULT, None)
        if not original_query.strip() or not original_answer.strip():
            st.warning("Please provide both the original question and answer.")
        else:
            try:
                bc = get_bc()
                count = bc.get_inference_count()
                if record_id > count:
                    st.error(
                        f"Record ID {record_id} does not exist. "
                        f"There are currently {count} inference records."
                    )
                    return

                svc = InferenceService(blockchain_service=bc)
                ok = svc.verify(
                    record_id, original_query.strip(), original_answer.strip()
                )
                record = bc.get_inference(record_id)
                payload = {
                    "record_id": int(record_id),
                    "passed": ok,
                    "computed_input_hash": sha256_text(original_query.strip()),
                    "computed_output_hash": sha256_text(original_answer.strip()),
                    "stored_input_hash": record.input_hash,
                    "stored_output_hash": record.output_hash,
                    "model_id": record.model_id,
                }
                st.session_state[_INFERENCE_RESULT] = payload
                queue_automatic_audit(
                    model_id=record.model_id,
                    operation="inference-integrity",
                    passed=ok,
                    details={
                        key: payload[key] for key in (
                            "record_id",
                            "computed_input_hash",
                            "computed_output_hash",
                            "stored_input_hash",
                            "stored_output_hash",
                        )
                    },
                )
            except Exception as exc:
                st.error(friendly_error(exc))

    result = st.session_state.get(_INFERENCE_RESULT)
    if not result:
        return

    st.divider()
    st.subheader(f"Result for record #{result['record_id']}")
    _verdict(
        result["passed"],
        "VERIFIED -- the hashes match the on-chain record. The data has not "
        "been tampered with.",
        "FAILED -- the hashes do NOT match. The question or answer may have "
        "been altered.",
    )
    with st.expander("Hash details", expanded=not result["passed"]):
        st.code(
            f"Computed input hash:  {result['computed_input_hash']}\n"
            f"On-chain input hash:  {result['stored_input_hash']}\n\n"
            f"Computed output hash: {result['computed_output_hash']}\n"
            f"On-chain output hash: {result['stored_output_hash']}"
        )


# ======================================================================
# Tab 2: Model hash verification (compare a known hash against the chain)
# ======================================================================

def _render_model_hash_tab() -> None:
    st.markdown(
        "Check a hash **you already hold** against the one the registry "
        "recorded at registration time. Nothing is read from disk, so this "
        "answers *\"is the hash I was given the registered one?\"* -- use it "
        "when someone sends you a hash out of band, or to confirm the value "
        "printed after training."
    )
    st.caption(
        "It cannot tell you whether the model file itself still matches that "
        "hash -- that is what the next tab does."
    )

    model_id_v = st.number_input("Model ID", min_value=1, step=1, key="mod_id")
    model_hash = st.text_input(
        "Model SHA-256 hash", placeholder="paste the 64-char hex hash here",
        help="The hash printed after training (in the provenance section).",
    )

    if st.button("Verify model", type="primary"):
        st.session_state.pop(_MODEL_HASH_RESULT, None)
        if not model_hash.strip():
            st.warning("Please provide the model hash.")
        else:
            try:
                bc = get_bc()
                count = bc.get_model_count()
                if model_id_v > count:
                    st.error(
                        f"Model ID {model_id_v} does not exist. "
                        f"There are currently {count} registered models."
                    )
                    return

                supplied = model_hash.strip()
                ok = bc.verify_model_hash(model_id_v, supplied)
                st.session_state[_MODEL_HASH_RESULT] = {
                    "model_id": int(model_id_v),
                    "supplied_hash": normalize_hash(supplied),
                    "passed": ok,
                }
                queue_automatic_audit(
                    model_id=int(model_id_v),
                    operation="model-hash-integrity",
                    passed=ok,
                    details={"supplied_model_hash": supplied},
                )
            except Exception as exc:
                st.error(friendly_error(exc))

    result = st.session_state.get(_MODEL_HASH_RESULT)
    if not result:
        return

    try:
        model = get_bc().get_model(result["model_id"])
    except Exception as exc:
        st.error(friendly_error(exc))
        return

    st.divider()
    st.subheader(f"Result for model #{result['model_id']}")
    _verdict(
        result["passed"],
        "VERIFIED -- the model hash matches the on-chain record.",
        "FAILED -- the hashes do not match.",
    )
    st.code(
        f"Supplied hash: {result['supplied_hash']}\n"
        f"On-chain hash: {normalize_hash(model.model_hash)}"
    )
    _render_parameter_comparison(model, result["supplied_hash"])


# ======================================================================
# Tab 3: Artifact verification (recompute from local path or Hub revision)
# ======================================================================

def _render_artifact_tab() -> None:
    st.markdown(
        "Read the model **where it actually lives** -- a local file/folder or "
        "a pinned Hugging Face revision (`repo_id@revision`) -- hash its bytes "
        "again, and compare that against the chain. This is the check that "
        "catches a modified model file, because the hash is derived from the "
        "artifact rather than supplied by hand."
    )
    st.caption(
        "The location is resolved from the `metadataURI` stored at "
        "registration, so you do not need to know where the file is."
    )

    model_id_a = st.number_input("Model ID", min_value=1, step=1, key="art_id")

    if st.button("Recompute and verify artifact", type="primary"):
        st.session_state.pop(_ARTIFACT_RESULT, None)
        try:
            bc = get_bc()
            count = bc.get_model_count()
            if model_id_a > count:
                st.error(f"Model ID {model_id_a} does not exist ({count} registered).")
                return

            model = bc.get_model(model_id_a)
            source = _artifact_source(model)
            if not source:
                st.warning("No artifact URI recorded for this model.")
                return

            with st.status("Recomputing artifact hash…", expanded=True) as status:
                status.write(f"Reading `{source}`…")
                computed = recompute_artifact_hash(source)
                status.update(label="Hash recomputed", state="complete")

            on_chain = normalize_hash(model.model_hash)
            match = computed.lower() == on_chain
            st.session_state[_ARTIFACT_RESULT] = {
                "model_id": int(model_id_a),
                "source": source,
                "computed_hash": computed.lower(),
                "stored_hash": on_chain,
                "passed": match,
            }
            queue_automatic_audit(
                model_id=int(model_id_a),
                operation="artifact-integrity",
                passed=match,
                details={
                    "artifact_source": source,
                    "computed_hash": computed,
                    "stored_hash": on_chain,
                },
            )
        except Exception as exc:
            st.error(friendly_error(exc))

    result = st.session_state.get(_ARTIFACT_RESULT)
    if not result:
        return

    try:
        model = get_bc().get_model(result["model_id"])
    except Exception as exc:
        st.error(friendly_error(exc))
        return

    st.divider()
    st.subheader(f"Result for model #{result['model_id']}")
    st.caption(f"Artifact source: `{result['source']}`")
    st.code(
        f"Recomputed hash: {result['computed_hash']}\n"
        f"On-chain hash:   {result['stored_hash']}"
    )
    _verdict(
        result["passed"],
        "VERIFIED -- the artifact is byte-identical to what was registered.",
        "FAILED -- the artifact differs from the on-chain record.",
    )
    if not result["passed"]:
        st.caption(
            "The parameters below are the fastest way to see whether this is a "
            "retrained model (settings differ) or a modified one (settings "
            "identical, bytes different)."
        )
    _render_parameter_comparison(model, result["computed_hash"])


# ======================================================================
# Tab 4: Tampering demo
# ======================================================================

def _render_attack_flow(result, on_chain_hash: str, detected: bool) -> None:
    """Walk through what the simulator did, with the real values it produced."""
    steps = list(result.steps)
    for index, step in enumerate(steps, start=1):
        with st.container(border=True):
            st.markdown(f"**Step {index} — {step.title}**")
            st.caption(step.detail)

    with st.container(border=True):
        st.markdown(f"**Step {len(steps) + 1} — Compare against the blockchain**")
        st.caption(
            "The registry returns the hash written when the model was "
            "registered. Because SHA-256 spreads any change across the whole "
            "digest, one altered byte is enough to make the two disagree."
        )
        col1, col2 = st.columns(2)
        with col1:
            st.caption("Registered on-chain")
            st.code(on_chain_hash, language=None)
        with col2:
            st.caption("Recomputed after the attack")
            st.code(result.tampered_hash, language=None)

    if detected:
        st.error(
            "DETECTED -- the tampered hash differs from the on-chain record. "
            "The blockchain successfully caught the manipulation."
        )
    else:
        st.warning("Hashes match -- attack was not detected (unexpected).")


def _render_tampering_tab() -> None:
    st.markdown(
        "Run a real attack against a copy of a registered model and watch the "
        "hash check catch it. Every stage below is shown with the values it "
        "actually produced: which numbers inside the model were rewritten, "
        "what they were before and after, and how the resulting hash compares "
        "to the chain."
    )
    st.caption(
        "The registered file is never modified -- each attack works on a "
        "temporary copy."
    )

    try:
        bc = get_bc()
        model_options = {
            f"{mid}: {m.model_name} v{m.model_version}": mid
            for mid, m in enumerate_models(bc)
        }
    except Exception:
        model_options = {}

    if not model_options:
        st.info("No registered models found. Train and register a model first.")
        return

    selected_label = st.selectbox(
        "Registered model", list(model_options.keys()), key="tamper_model"
    )
    selected_mid = model_options[selected_label]
    model = bc.get_model(selected_mid)

    models_dir = Path(Config.MODELS_DIR)
    candidates = list(models_dir.glob(f"{model.model_name}_v{model.model_version}*"))
    sklearn_candidates = [c for c in candidates if c.suffix == ".joblib"]

    if not sklearn_candidates:
        st.warning(
            f"No `.joblib` file found for {model.model_name} "
            f"v{model.model_version} in `{models_dir}`. Train an sklearn model "
            f"and register it first."
        )
        return

    model_file = sklearn_candidates[0]
    st.caption(f"Model file: `{model_file.name}`")

    # Recover the dataset and columns the model was trained on so the accuracy
    # impact below is measured on the right data (not always IMDB).
    train_params = parse_onchain_params(model.training_params) or {}
    train_dataset = train_params.get("dataset", "imdb")
    text_column = train_params.get("text_column", "text")
    label_column = train_params.get("label_column", "label")

    available_attacks = TamperingSimulator().supported_attacks(str(model_file))
    attack = st.selectbox(
        "Attack type", available_attacks,
        help=(
            "Weight poisoning -- perturbs classifier parameters (~10%).  \n"
            "Backdoor injection -- shifts the decision boundary.  \n"
            "Bit-flip -- randomly corrupts bytes in the raw file."
        ),
    )
    measure_accuracy = st.checkbox(
        "Also measure the accuracy impact",
        value=False,
        help=f"Scores the original and tampered model on 200 `{train_dataset}` "
        "samples. Downloads the dataset if it is not cached yet.",
        disabled=attack == "Bit-flip (binary corruption)",
    )

    if st.button("Simulate attack", type="primary"):
        st.session_state.pop(_TAMPERING_RESULT, None)
        sim = TamperingSimulator()
        with st.status("Simulating attack…", expanded=True) as status:
            status.write(f"Applying {attack} to a copy of `{model_file.name}`…")
            try:
                if attack == "Weight poisoning":
                    result = sim.poison_weights(str(model_file))
                elif attack == "Backdoor injection":
                    result = sim.inject_backdoor(str(model_file))
                else:
                    result = sim.flip_bits(str(model_file))
            except Exception as exc:
                status.update(label="Attack failed", state="error")
                st.error(friendly_error(exc))
                return

            if measure_accuracy and attack != "Bit-flip (binary corruption)":
                status.write(f"Scoring both models on `{train_dataset}`…")
                try:
                    result.accuracy_before = sim.evaluate_sklearn(
                        str(model_file), 200, train_dataset, text_column, label_column
                    )
                    result.accuracy_after = sim.evaluate_sklearn(
                        result.tampered_path, 200, train_dataset,
                        text_column, label_column,
                    )
                except Exception as exc:
                    st.caption(f"Could not evaluate accuracy: {exc}")
            status.update(label="Attack simulated", state="complete", expanded=False)

        on_chain_hash = normalize_hash(model.model_hash)
        detected = on_chain_hash != result.tampered_hash.lower()
        st.session_state[_TAMPERING_RESULT] = {
            "model_id": int(selected_mid),
            "model_file": model_file.name,
            "on_chain_hash": on_chain_hash,
            "detected": detected,
            "result": result,
        }
        queue_automatic_audit(
            model_id=int(selected_mid),
            operation="tampering-detection",
            passed=detected,
            details={
                "attack": result.attack_name,
                "original_hash": on_chain_hash,
                "tampered_hash": result.tampered_hash,
                "target": result.target,
                "values_changed": result.changed,
            },
        )

    state = st.session_state.get(_TAMPERING_RESULT)
    if not state:
        return

    result = state["result"]
    st.divider()
    st.subheader(f"{result.attack_name} on `{state['model_file']}`")
    st.caption(result.attack_description)

    st.markdown(f"**What was modified:** `{result.target or 'n/a'}`")
    c1, c2 = st.columns(2)
    c1.metric(
        "Values changed",
        f"{result.changed:,}" + (f" of {result.total:,}" if result.total else ""),
    )
    c2.metric("File size after attack", f"{result.tampered_size:,} bytes")

    if result.samples:
        st.markdown("**Exactly which values changed** (first few)")
        st.dataframe(
            [
                {"Location": s.location, "Before": str(s.before), "After": str(s.after)}
                for s in result.samples
            ],
            hide_index=True,
        )

    st.markdown("**How the attack and the detection work, step by step**")
    _render_attack_flow(result, state["on_chain_hash"], state["detected"])

    if result.accuracy_before is not None and result.accuracy_after is not None:
        st.markdown("**Accuracy impact**")
        a1, a2 = st.columns(2)
        a1.metric("Accuracy (original)", f"{result.accuracy_before:.2%}")
        a2.metric(
            "Accuracy (tampered)", f"{result.accuracy_after:.2%}",
            delta=f"{result.accuracy_after - result.accuracy_before:+.2%}",
            delta_color="inverse",
        )


# ======================================================================
# Page
# ======================================================================

page_header(
    "Verification",
    "Re-derive a hash from the artifact or text you have and compare it with "
    "what the chain recorded. Every check you run is itself written back as an "
    "on-chain audit record.",
)
render_automatic_audit_status()

with st.expander("Which check should I use?"):
    st.markdown(
        "- **Verify inference record** -- proves a question/answer pair is the "
        "one that was recorded for an inference.\n"
        "- **Verify model hash** -- compares a hash you already have with the "
        "registry. It never touches the model file, so it only proves the "
        "*hash* is the registered one.\n"
        "- **Verify artifact** -- re-reads the model from disk or the Hub and "
        "derives the hash itself, then compares. This is the check that "
        "detects a modified model.\n"
        "- **Tampering demo** -- attacks a copy of a registered model so you "
        "can watch the artifact check fail."
    )

choice = persistent_tabs("verify_tab", _TABS)
st.divider()

if choice == _TABS[0]:
    _render_inference_tab()
elif choice == _TABS[1]:
    _render_model_hash_tab()
elif choice == _TABS[2]:
    _render_artifact_tab()
else:
    _render_tampering_tab()
