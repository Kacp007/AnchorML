"""Verify -- check inference/model integrity and demonstrate tampering detection."""

import sys
from pathlib import Path

_FRONTEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_FRONTEND_DIR.parent / "backend"))
sys.path.insert(0, str(_FRONTEND_DIR))

import streamlit as st

from blockchain_service import BlockchainService
from config import Config
from hash_calculator import sha256_text
from inference import InferenceService
from tampering import TamperingSimulator
from verification import recompute_artifact_hash
from components.ui import friendly_error, page_header

page_header("Verification")

tab1, tab2, tab3, tab4 = st.tabs([
    "Verify inference record",
    "Verify model hash",
    "Verify artifact (local / Hub)",
    "Tampering demo",
])


# ======================================================================
# Tab 1: Inference verification
# ======================================================================
with tab1:
    st.markdown(
        "Re-compute SHA-256 hashes from the original question and answer, "
        "then compare them against the record stored on the blockchain."
    )

    record_id = st.number_input("Record ID", min_value=1, step=1, key="inf_rid")
    original_query = st.text_area("Original question", key="inf_q")
    original_answer = st.text_area("Original answer", key="inf_a")

    if st.button("Verify inference", type="primary"):
        if not original_query.strip() or not original_answer.strip():
            st.warning("Please provide both the original question and answer.")
        else:
            try:
                bc = BlockchainService()
                count = bc.get_inference_count()
                if record_id > count:
                    st.error(
                        f"Record ID {record_id} does not exist. "
                        f"There are currently {count} inference records."
                    )
                    st.stop()

                svc = InferenceService(blockchain_service=bc)
                ok = svc.verify(record_id, original_query.strip(), original_answer.strip())

                if ok:
                    st.success(
                        "VERIFIED -- the hashes match the on-chain record. "
                        "The data has not been tampered with."
                    )
                else:
                    st.error(
                        "FAILED -- the hashes do NOT match. "
                        "The question or answer may have been altered."
                    )

                with st.expander("Hash details"):
                    ih = sha256_text(original_query.strip())
                    oh = sha256_text(original_answer.strip())
                    r = bc.get_inference(record_id)
                    st.code(
                        f"Computed input hash:  {ih}\n"
                        f"On-chain input hash:  {r.input_hash}\n\n"
                        f"Computed output hash: {oh}\n"
                        f"On-chain output hash: {r.output_hash}"
                    )
            except Exception as e:
                st.error(friendly_error(e))


# ======================================================================
# Tab 2: Model hash verification (compare a known hash against the chain)
# ======================================================================
with tab2:
    st.markdown(
        "Verify that a model SHA-256 hash matches the one recorded on the "
        "blockchain at registration time."
    )

    model_id_v = st.number_input("Model ID", min_value=1, step=1, key="mod_id")
    model_hash = st.text_input(
        "Model SHA-256 hash", placeholder="paste the 64-char hex hash here",
        help="The hash printed after training (in the provenance section).",
    )

    if st.button("Verify model", type="primary"):
        if not model_hash.strip():
            st.warning("Please provide the model hash.")
        else:
            try:
                bc = BlockchainService()
                count = bc.get_model_count()
                if model_id_v > count:
                    st.error(
                        f"Model ID {model_id_v} does not exist. "
                        f"There are currently {count} registered models."
                    )
                    st.stop()

                ok = bc.verify_model_hash(model_id_v, model_hash.strip())
                if ok:
                    st.success("VERIFIED -- the model hash matches the on-chain record.")
                else:
                    st.error("FAILED -- the hashes do not match.")
            except Exception as e:
                st.error(friendly_error(e))


# ======================================================================
# Tab 3: Artifact verification (recompute from local path or Hub revision)
# ======================================================================
with tab3:
    st.markdown(
        "Recompute a model's content hash from where it actually lives -- a "
        "local file/folder or a pinned Hugging Face revision "
        "(`repo_id@revision`) -- and compare it against the on-chain record."
    )

    model_id_a = st.number_input("Model ID", min_value=1, step=1, key="art_id")

    if st.button("Recompute and verify artifact", type="primary"):
        try:
            bc = BlockchainService()
            count = bc.get_model_count()
            if model_id_a > count:
                st.error(f"Model ID {model_id_a} does not exist ({count} registered).")
                st.stop()

            m = bc.get_model(model_id_a)
            source = m.metadata_uri
            st.caption(f"Artifact source: `{source or '(none recorded)'}`")

            with st.status("Recomputing artifact hash…", expanded=True) as status:
                if not source:
                    st.warning("No artifact URI recorded for this model.")
                    st.stop()
                computed = recompute_artifact_hash(source)
                status.update(label="Hash recomputed", state="complete")

            on_chain = m.model_hash.replace("0x", "")
            match = computed.lower() == on_chain.lower()
            st.code(
                f"Recomputed hash: {computed}\n"
                f"On-chain hash:   {on_chain}"
            )
            if match:
                st.success("VERIFIED -- the artifact is byte-identical to what was registered.")
            else:
                st.error("FAILED -- the artifact differs from the on-chain record.")
        except Exception as e:
            st.error(friendly_error(e))


# ======================================================================
# Tab 4: Tampering demo
# ======================================================================
with tab4:
    st.markdown(
        "Simulate real attacks on a trained model file and see whether the "
        "blockchain detects the manipulation. The system creates a copy of the "
        "model, applies the attack, recomputes the SHA-256 hash, and compares "
        "it against the hash stored on-chain."
    )

    try:
        bc = BlockchainService()
        model_count = bc.get_model_count()
    except Exception:
        model_count = 0

    if model_count == 0:
        st.info("No registered models found. Train and register a model first.")
    else:
        model_options = {}
        for mid in range(1, model_count + 1):
            try:
                m = bc.get_model(mid)
                model_options[f"{mid}: {m.model_name} v{m.model_version}"] = mid
            except Exception:
                pass

        if not model_options:
            st.warning("Could not load model metadata from blockchain.")
        else:
            selected_label = st.selectbox(
                "Registered model", list(model_options.keys()), key="tamper_model"
            )
            selected_mid = model_options[selected_label]
            m = bc.get_model(selected_mid)

            models_dir = Path(Config.MODELS_DIR)
            candidates = list(models_dir.glob(f"{m.model_name}_v{m.model_version}*"))
            sklearn_candidates = [c for c in candidates if c.suffix == ".joblib"]

            if not sklearn_candidates:
                st.warning(
                    f"No `.joblib` file found for {m.model_name} v{m.model_version} "
                    f"in `{models_dir}`. Train an sklearn model and register it first."
                )
            else:
                model_file = sklearn_candidates[0]
                st.caption(f"Model file: `{model_file.name}`")

                sim_probe = TamperingSimulator()
                available_attacks = sim_probe.supported_attacks(str(model_file))

                attack = st.selectbox(
                    "Attack type", available_attacks,
                    help=(
                        "Weight poisoning -- perturbs classifier parameters (~10%).  \n"
                        "Backdoor injection -- shifts the decision boundary.  \n"
                        "Bit-flip -- randomly corrupts bytes in the raw file."
                    ),
                )

                if st.button("Simulate attack", type="primary"):
                    sim = TamperingSimulator()
                    with st.status("Simulating attack…", expanded=True) as status:
                        status.write(f"Applying {attack} to a copy of `{model_file.name}`…")
                        if attack == "Weight poisoning":
                            result = sim.poison_weights(str(model_file))
                        elif attack == "Backdoor injection":
                            result = sim.inject_backdoor(str(model_file))
                        else:
                            result = sim.flip_bits(str(model_file))
                        status.update(label="Attack simulated", state="complete", expanded=False)

                    st.subheader("Results")
                    st.markdown(f"**Attack:** {result.attack_name}")
                    st.caption(result.attack_description)

                    on_chain_hash = m.model_hash.replace("0x", "")
                    hashes_match = on_chain_hash.lower() == result.tampered_hash.lower()

                    col1, col2 = st.columns(2)
                    with col1:
                        st.text_input("Original hash (on-chain)", value=on_chain_hash, disabled=True)
                    with col2:
                        st.text_input("Tampered hash (after attack)", value=result.tampered_hash, disabled=True)

                    if hashes_match:
                        st.warning("Hashes match -- attack was not detected (unexpected).")
                    else:
                        st.error(
                            "DETECTED -- the tampered hash differs from the on-chain "
                            "record. The blockchain successfully caught the manipulation."
                        )

                    if attack != "Bit-flip (binary corruption)":
                        with st.expander("Accuracy impact"):
                            st.caption("Evaluating original vs tampered on 200 IMDB samples…")
                            try:
                                acc_before = sim.evaluate_sklearn(str(model_file), 200)
                                acc_after = sim.evaluate_sklearn(result.tampered_path, 200)
                                c1, c2 = st.columns(2)
                                c1.metric("Accuracy (original)", f"{acc_before:.2%}")
                                c2.metric(
                                    "Accuracy (tampered)", f"{acc_after:.2%}",
                                    delta=f"{acc_after - acc_before:+.2%}", delta_color="inverse",
                                )
                            except Exception as e:
                                st.caption(f"Could not evaluate: {e}")
