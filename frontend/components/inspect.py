"""Inspect page -- one registered model, every check that applies to it."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from anchor_ml.benchmark import read_latest_general_benchmark
from components.audit import queue_automatic_audit, render_automatic_audit_status
from components import charts
from components.ui import (
    INSPECT_MODEL_KEY,
    INSPECT_PENDING_KEY,
    INSPECT_RECORD_KEY,
    enumerate_models,
    format_accuracy,
    format_duration_ms,
    format_timestamp,
    friendly_error,
    get_bc,
    node_status,
    page_header,
    param_comparison,
    persistent_tabs,
    section,
    short_hash,
)
from anchor_ml.core.config import Config
from anchor_ml.core.hashing import normalize_hash, sha256_text
from anchor_ml.inference import InferenceService
from anchor_ml.provenance.manifest import manifest_matches_hash, read_manifest
from anchor_ml.integrity.tampering import TamperingSimulator
from anchor_ml.training.telemetry import read_training_telemetry
from anchor_ml.training.params_store import (
    diff_params,
    parse_onchain_params,
    read_params_snapshot,
)
from anchor_ml.integrity.verification import recompute_artifact_hash

_SECTIONS = ["Overview", "Integrity", "Inferences", "Tampering"]
_INFERENCE_RESULT = "inspect_result_inference"
_CLAIMED_HASH_RESULT = "inspect_result_claimed_hash"
_ARTIFACT_RESULT = "inspect_result_artifact"
_TAMPERING_RESULT = "inspect_result_tampering"
_PICKER_KEY = "inspect_model_picker"
_HASH_KEY = "inspect_hash_input"
_TAB_KEY = "inspect_tab"


def render_inspect_page() -> None:
    page_header(
        "Inspect",
        "Pick a registered model, then run every check that applies to it: "
        "provenance, training cost, artifact integrity, inference records, "
        "and a tampering demo.",
    )
    render_automatic_audit_status()

    try:
        bc = get_bc()
    except Exception as exc:
        st.error(friendly_error(exc))
        st.stop()
    if not node_status(bc):
        st.stop()

    _apply_pending_navigation(bc)
    model = _render_subject_bar(bc)
    if model is None:
        return

    st.divider()
    choice = persistent_tabs(_TAB_KEY, _SECTIONS)
    st.divider()
    if choice == "Overview":
        _render_overview(bc, model)
    elif choice == "Integrity":
        _render_integrity(model)
    elif choice == "Inferences":
        _render_inferences(bc, model)
    else:
        _render_tampering(model)


def _apply_pending_navigation(bc) -> None:
    """Consume a deep-link from Blockchain / Dashboard / Train / Inference."""
    pending = st.session_state.pop(INSPECT_PENDING_KEY, None)
    if not pending:
        return
    model_id = pending.get("model_id")
    query_hash = pending.get("query_hash")
    if model_id is None and query_hash:
        found = bc.find_model_by_hash(query_hash)
        if found is not None:
            model_id = found.model_id
            st.session_state[_HASH_KEY] = query_hash
        else:
            st.session_state[_HASH_KEY] = query_hash
            st.warning("No registered model matches that hash.")
    if model_id is not None:
        st.session_state[INSPECT_MODEL_KEY] = int(model_id)
        _sync_picker_label(bc, int(model_id))
    if pending.get("record_id") is not None:
        record_id = int(pending["record_id"])
        st.session_state[INSPECT_RECORD_KEY] = record_id
        st.session_state["inspect_inf_rid"] = record_id
    section_name = pending.get("section")
    if section_name in _SECTIONS:
        st.session_state[_TAB_KEY] = section_name
        st.session_state[f"{_TAB_KEY}__selected"] = section_name


def _sync_picker_label(bc, model_id: int) -> None:
    """Point the model dropdown at *model_id* before the widget is created."""
    try:
        model = bc.get_model(int(model_id))
    except Exception:
        return
    st.session_state[_PICKER_KEY] = (
        f"{model.model_id}: {model.model_name} v{model.model_version}"
    )


def _render_subject_bar(bc):
    """Dropdown + hash lookup. Returns the selected ModelRecord or None."""
    options = {
        f"{mid}: {m.model_name} v{m.model_version}": mid
        for mid, m in enumerate_models(bc)
    }
    current_id = st.session_state.get(INSPECT_MODEL_KEY)
    if current_id is not None and current_id not in options.values():
        try:
            extra = bc.get_model(int(current_id))
            options = {
                f"{extra.model_id}: {extra.model_name} v{extra.model_version}": extra.model_id,
                **options,
            }
        except Exception:
            pass
    col_pick, col_hash = st.columns([3, 2])
    with col_pick:
        if options:
            selected_label = st.selectbox(
                "Registered model",
                list(options),
                key=_PICKER_KEY,
                help="The subject of every check on this page.",
            )
            st.session_state[INSPECT_MODEL_KEY] = options[selected_label]
        else:
            st.info("No registered models yet. Train and register one first.")

    with col_hash:
        st.text_input(
            "Or find by hash",
            key=_HASH_KEY,
            placeholder="model / dataset / provenance SHA-256",
            help="Looks up a model, provenance, or dataset hash on the registry.",
        )
        if st.button("Find", disabled=not str(st.session_state.get(_HASH_KEY, "")).strip()):
            found = bc.find_model_by_hash(st.session_state[_HASH_KEY])
            if found is None:
                st.warning("No registered model matches that hash.")
            else:
                st.session_state[INSPECT_MODEL_KEY] = found.model_id
                _sync_picker_label(bc, found.model_id)
                st.rerun()

    model_id = st.session_state.get(INSPECT_MODEL_KEY)
    if model_id is None:
        return None
    try:
        return bc.get_model(int(model_id))
    except Exception as exc:
        st.error(friendly_error(exc))
        return None


def _artifact_source(model) -> str:
    manifest = read_manifest(model.metadata_uri)
    if manifest and manifest.get("artifact_uri"):
        return str(manifest["artifact_uri"])
    return model.metadata_uri


def _local_sklearn_path(model) -> Optional[Path]:
    """The active network's local artifact for *model* (namespaced first)."""
    candidates = [
        path
        for path in Config.CONTEXT.state.models.glob(f"{model.model_name}_v{model.model_version}*")
        if path.suffix == ".joblib"
    ]
    return candidates[0] if candidates else None


def _inferences_for_model(bc, model_id: int, limit: int = 50) -> List:
    try:
        count = bc.get_inference_count()
    except Exception:
        return []
    found = []
    for record_id in range(count, 0, -1):
        try:
            record = bc.get_inference(record_id)
        except Exception:
            continue
        if int(record.model_id) == int(model_id):
            found.append(record)
            if len(found) >= limit:
                break
    return found


def _verdict(passed: bool, ok_text: str, fail_text: str) -> None:
    (st.success if passed else st.error)(ok_text if passed else fail_text)


def _render_parameter_comparison(model, artifact_hash: str) -> None:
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
            "the values registered on-chain are shown."
        )
        st.dataframe(
            [{"Parameter": k, "Value": str(v)} for k, v in sorted(registered.items())],
            hide_index=True,
        )
        return
    if not registered:
        st.dataframe(
            [{"Parameter": k, "Value": str(v)} for k, v in sorted(local.items())],
            hide_index=True,
        )
        return
    param_comparison(
        diff_params(registered, local), "On-chain record", "Local artifact"
    )
    trained_at = snapshot.get("trained_at") or "unknown"
    st.caption(
        f"Local snapshot: `params_{normalize_hash(artifact_hash)[:16]}….json` · "
        f"trained {trained_at}"
    )


# ----------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------

def _render_overview(bc, model) -> None:
    telemetry = read_training_telemetry(model.model_hash)
    _render_identity(model)
    _render_training_performance(telemetry)
    _render_synthetic_comparison(telemetry)
    _render_provenance(model)
    _render_audits(bc, model)


def _render_identity(model) -> None:
    section("Registered model", "On-chain identity for the selected subject.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model ID", model.model_id)
    m2.metric("Accuracy", format_accuracy(model.accuracy))
    m3.metric("Type", model.model_type or "-")
    m4.metric("Registered", format_timestamp(model.timestamp))
    st.caption(
        f"{model.model_name} v{model.model_version} · "
        f"owner {short_hash(model.owner, 10, 6)}"
    )
    st.code(
        f"Model hash:      {model.model_hash}\n"
        f"Dataset hash:    {model.dataset_hash}\n"
        f"Provenance hash: {model.provenance_hash}\n"
        f"Metadata URI:    {model.metadata_uri}"
    )


def _render_training_performance(telemetry: Optional[Dict[str, Any]]) -> None:
    section(
        "Training performance",
        "Wall-clock time and registration cost captured for this run.",
    )
    if not telemetry:
        st.info(
            "No per-training telemetry for this model. It may have been "
            "registered before measurements were introduced."
        )
        return

    training = telemetry.get("training") or {}
    registration = telemetry.get("registration") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training time", format_duration_ms(training.get("total_ms")))
    c2.metric("Registration time", format_duration_ms(registration.get("total_ms")))
    gas_used = registration.get("gas_used")
    c3.metric("Registration gas", f"{gas_used:,.0f}" if gas_used is not None else "n/a")
    cost_eth = registration.get("tx_cost_eth")
    c4.metric(
        "Transaction cost",
        f"{cost_eth:.10f} ETH" if isinstance(cost_eth, (int, float)) else "n/a",
    )

    st.altair_chart(charts.training_operation_chart(telemetry), width="stretch")
    st.caption(
        "For MetaMask registrations, **Transaction signing** is the wait until "
        "the wallet returns a hash. **Block mining** is the wait for the receipt. "
        "Submission happens inside MetaMask, so its counter is 0 rather than empty."
    )
    if registration:
        with st.expander("Registration transaction details"):
            st.json(registration)
    else:
        st.warning("Training was measured, but no registration receipt was stored.")
    started_at = training.get("started_at")
    completed_at = training.get("completed_at")
    if started_at or completed_at:
        st.caption(f"Started: {started_at or 'n/a'} · Completed: {completed_at or 'n/a'}")


def _render_synthetic_comparison(telemetry: Optional[Dict[str, Any]]) -> None:
    """Compare this run's registerModel receipt to the last general benchmark."""
    baseline = read_latest_general_benchmark()
    registration = (telemetry or {}).get("registration") or {}
    synthetic = ((baseline or {}).get("results") or {}).get("register") or {}
    actual_gas = registration.get("gas_used")
    synthetic_gas = synthetic.get("avg_gas")
    if not actual_gas or not synthetic_gas:
        if telemetry and registration.get("gas_used") and not baseline:
            st.caption(
                "Run the **Benchmarks** page once to compare this registration "
                "against the synthetic `registerModel` baseline."
            )
        return

    section(
        "Synthetic baseline vs this registration",
        "Gas is the comparable figure: the general suite uses empty "
        "`training_params` and an operator key, while this run stores the "
        "real JSON and waits on MetaMask.",
    )
    delta = float(actual_gas) - float(synthetic_gas)
    c1, c2, c3 = st.columns(3)
    c1.metric("Synthetic register gas", f"{synthetic_gas:,.0f}")
    c2.metric("This registration gas", f"{actual_gas:,.0f}")
    c3.metric("Difference", f"{delta:+,.0f}")
    st.altair_chart(
        charts.named_bar_chart(
            [
                {"label": "Synthetic registerModel", "value": float(synthetic_gas)},
                {"label": "This training", "value": float(actual_gas)},
            ],
            title="registerModel gas: baseline vs this run",
            value_title="Gas units",
        ),
        width="stretch",
    )

    synthetic_ms = synthetic.get("avg_ms")
    actual_ms = registration.get("total_ms")
    if isinstance(synthetic_ms, (int, float)) and isinstance(actual_ms, (int, float)):
        st.caption(
            f"Latency is not like-for-like: synthetic average "
            f"{format_duration_ms(synthetic_ms)} (operator key, instant Anvil mine) "
            f"vs this run {format_duration_ms(actual_ms)} (includes wallet confirmation)."
        )
    saved_at = (baseline or {}).get("saved_at")
    if saved_at:
        st.caption(f"Baseline saved {saved_at}.")


def _render_provenance(model) -> None:
    section("Provenance", "Off-chain manifest committed to by provenanceHash.")
    _render_parameter_comparison(model, model.model_hash)
    manifest = read_manifest(model.metadata_uri)
    manifest_ok = (
        manifest_matches_hash(manifest, model.provenance_hash) if manifest else None
    )
    if not manifest:
        st.info(
            "No local manifest is available for this model. It may have been "
            "trained elsewhere or pushed only to the Hub."
        )
        return
    if manifest_ok:
        st.success("Off-chain manifest found and its hash matches the chain.")
    else:
        st.warning(
            "Off-chain manifest found but its hash does NOT match the "
            "on-chain provenance hash."
        )
    metrics = manifest.get("metrics") or {}
    if metrics:
        st.markdown("**Off-chain metrics**")
        cols = st.columns(min(4, len(metrics)) or 1)
        for col, (key, value) in zip(cols, metrics.items()):
            col.metric(
                key.replace("_", " "),
                f"{value:.4f}" if isinstance(value, (int, float)) else str(value),
            )
    with st.expander("Full manifest (environment, parameters, label map)"):
        st.json(manifest)


def _render_audits(bc, model) -> None:
    try:
        audit_ids = bc.get_audits_by_model(model.model_id)
    except Exception:
        audit_ids = []
    if not audit_ids:
        return
    st.markdown("**Audits for this model**")
    rows, reports = [], {}
    for audit_id in audit_ids:
        try:
            audit = bc.get_audit(int(audit_id))
        except Exception:
            continue
        rows.append(
            {
                "Audit ID": audit.audit_id,
                "Type": audit.audit_type,
                "Score": audit.score,
                "Passed": audit.is_passed,
                "Auditor": short_hash(audit.auditor, 10, 6),
                "Recorded": format_timestamp(audit.timestamp),
            }
        )
        reports[f"Audit #{audit.audit_id}"] = audit.result
    if rows:
        st.dataframe(rows, hide_index=True)
        with st.expander("Audit reports (as written on-chain)"):
            st.json(reports)


# ----------------------------------------------------------------------
# Integrity
# ----------------------------------------------------------------------

def _render_integrity(model) -> None:
    st.markdown(
        "Finding the model by hash only proves the **registry entry** exists. "
        "Recomputing from the artifact is the check that the **bytes on disk "
        "or the Hub** still match that entry."
    )
    _render_artifact_check(model)
    st.divider()
    _render_claimed_hash_check(model)


def _render_artifact_check(model) -> None:
    section(
        "Recompute artifact hash",
        "Read the model where it lives and compare SHA-256 to the chain.",
    )
    source = _artifact_source(model)
    if source:
        st.caption(f"Artifact source: `{source}`")
    else:
        st.warning("No artifact URI recorded for this model.")
        return

    if st.button("Recompute and verify artifact", type="primary"):
        st.session_state.pop(_ARTIFACT_RESULT, None)
        try:
            with st.status("Recomputing artifact hash…", expanded=True) as status:
                status.write(f"Reading `{source}`…")
                started = time.perf_counter()
                computed = recompute_artifact_hash(source)
                elapsed_ms = (time.perf_counter() - started) * 1000
                status.update(label="Hash recomputed", state="complete")
            on_chain = normalize_hash(model.model_hash)
            st.session_state[_ARTIFACT_RESULT] = {
                "model_id": int(model.model_id),
                "source": source,
                "computed_hash": computed.lower(),
                "stored_hash": on_chain,
                "passed": computed.lower() == on_chain,
                "elapsed_ms": elapsed_ms,
                "size_bytes": _artifact_size_bytes(source),
            }
            queue_automatic_audit(
                model_id=int(model.model_id),
                operation="artifact-integrity",
                passed=computed.lower() == on_chain,
                details={
                    "artifact_source": source,
                    "computed_hash": computed,
                    "stored_hash": on_chain,
                },
            )
        except Exception as exc:
            st.error(friendly_error(exc))

    result = st.session_state.get(_ARTIFACT_RESULT)
    if not result or int(result.get("model_id") or 0) != int(model.model_id):
        return

    st.code(
        f"Recomputed hash: {result['computed_hash']}\n"
        f"On-chain hash:   {result['stored_hash']}"
    )
    _verdict(
        result["passed"],
        "VERIFIED -- the artifact is byte-identical to what was registered.",
        "FAILED -- the artifact differs from the on-chain record.",
    )
    st.caption(
        f"Recompute took {format_duration_ms(result.get('elapsed_ms'))} "
        f"over {result.get('size_bytes', 0):,} bytes."
    )
    _render_hash_time_comparison(result)
    if not result["passed"]:
        st.caption(
            "If parameters differ this is likely a retrained model; if they "
            "match, the bytes were modified after registration."
        )
    _render_parameter_comparison(model, result["computed_hash"])


def _artifact_size_bytes(source: str) -> int:
    path = Path(source)
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return 0


def _render_hash_time_comparison(result: Dict[str, Any]) -> None:
    baseline = read_latest_general_benchmark()
    hashing = ((baseline or {}).get("results") or {}).get("hashing") or []
    size_bytes = result.get("size_bytes") or 0
    elapsed = result.get("elapsed_ms")
    if not hashing or not size_bytes or not isinstance(elapsed, (int, float)):
        return
    size_kb = size_bytes / 1024
    nearest = min(
        hashing,
        key=lambda row: abs(float(row.get("size_kb") or 0) - size_kb),
    )
    synthetic_ms = nearest.get("avg_ms")
    synthetic_kb = nearest.get("size_kb")
    if not isinstance(synthetic_ms, (int, float)):
        return
    st.caption(
        f"Nearest synthetic SHA-256 baseline: {synthetic_kb:g} KB in "
        f"{format_duration_ms(synthetic_ms)} (in-memory random bytes). "
        f"This recompute is disk-bound and includes the full artifact tree."
    )


def _render_claimed_hash_check(model) -> None:
    section(
        "Compare a claimed hash",
        "Paste a hash you were given out of band. This never reads the file; "
        "it only asks whether that digest is the one stored for this model.",
    )
    claimed = st.text_input(
        "Claimed SHA-256",
        placeholder="64-character hex hash",
        key="inspect_claimed_hash",
    )
    if st.button("Compare claimed hash"):
        st.session_state.pop(_CLAIMED_HASH_RESULT, None)
        if not claimed.strip():
            st.warning("Please provide a hash.")
        else:
            supplied = normalize_hash(claimed)
            on_chain = normalize_hash(model.model_hash)
            passed = supplied == on_chain
            st.session_state[_CLAIMED_HASH_RESULT] = {
                "model_id": int(model.model_id),
                "supplied": supplied,
                "on_chain": on_chain,
                "passed": passed,
            }
            queue_automatic_audit(
                model_id=int(model.model_id),
                operation="model-hash-integrity",
                passed=passed,
                details={"supplied_model_hash": claimed.strip()},
            )

    result = st.session_state.get(_CLAIMED_HASH_RESULT)
    if not result or int(result.get("model_id") or 0) != int(model.model_id):
        return
    st.code(
        f"Supplied hash: {result['supplied']}\n"
        f"On-chain hash: {result['on_chain']}"
    )
    _verdict(
        result["passed"],
        "VERIFIED -- the claimed hash is the registered one.",
        "FAILED -- the claimed hash is not the registered one.",
    )


# ----------------------------------------------------------------------
# Inferences
# ----------------------------------------------------------------------

def _render_inferences(bc, model) -> None:
    st.markdown(
        "Records already attributed to this model. Re-hash the original "
        "question and answer to confirm the on-chain input/output hashes."
    )
    records = _inferences_for_model(bc, model.model_id)
    if not records:
        st.info("No inference records are attributed to this model yet.")
        return

    rows = [
        {
            "ID": rec.record_id,
            "Input hash": short_hash(rec.input_hash, 18, 4),
            "Output hash": short_hash(rec.output_hash, 18, 4),
            "Time": format_timestamp(rec.timestamp),
        }
        for rec in records
    ]
    st.dataframe(rows, hide_index=True)

    ids = [int(rec.record_id) for rec in records]
    preselect = st.session_state.get(INSPECT_RECORD_KEY)
    index = ids.index(int(preselect)) if preselect in ids else 0
    if st.session_state.get("inspect_inf_rid") not in ids:
        st.session_state["inspect_inf_rid"] = ids[index]
    record_id = st.selectbox("Record to verify", ids, key="inspect_inf_rid")
    st.session_state[INSPECT_RECORD_KEY] = int(record_id)

    last = st.session_state.get("last_inference") or {}
    default_q = last.get("question", "") if last.get("record_id") == record_id else ""
    default_a = last.get("answer", "") if last.get("record_id") == record_id else ""
    if st.session_state.get("inspect_inf_bound_rid") != record_id:
        st.session_state["inspect_inf_q"] = default_q
        st.session_state["inspect_inf_a"] = default_a
        st.session_state["inspect_inf_bound_rid"] = record_id
    if default_q:
        st.caption("Pre-filled from your most recent inference on the Inference page.")
    original_query = st.text_area("Original question", key="inspect_inf_q")
    original_answer = st.text_area("Original answer", key="inspect_inf_a")

    if st.button("Verify inference", type="primary"):
        st.session_state.pop(_INFERENCE_RESULT, None)
        if not original_query.strip() or not original_answer.strip():
            st.warning("Please provide both the original question and answer.")
        else:
            try:
                record = bc.get_inference(int(record_id))
                if int(record.model_id) != int(model.model_id):
                    st.error("That record is not attributed to this model.")
                    return
                ok = InferenceService(blockchain_service=bc).verify(
                    int(record_id), original_query.strip(), original_answer.strip()
                )
                payload = {
                    "record_id": int(record_id),
                    "model_id": int(model.model_id),
                    "passed": ok,
                    "computed_input_hash": sha256_text(original_query.strip()),
                    "computed_output_hash": sha256_text(original_answer.strip()),
                    "stored_input_hash": record.input_hash,
                    "stored_output_hash": record.output_hash,
                }
                st.session_state[_INFERENCE_RESULT] = payload
                queue_automatic_audit(
                    model_id=int(model.model_id),
                    operation="inference-integrity",
                    passed=ok,
                    details={
                        key: payload[key]
                        for key in (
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
    if not result or int(result.get("model_id") or 0) != int(model.model_id):
        return
    st.subheader(f"Result for record #{result['record_id']}")
    _verdict(
        result["passed"],
        "VERIFIED -- the hashes match the on-chain record.",
        "FAILED -- the hashes do NOT match. The question or answer may have been altered.",
    )
    with st.expander("Hash details", expanded=not result["passed"]):
        st.code(
            f"Computed input hash:  {result['computed_input_hash']}\n"
            f"On-chain input hash:  {result['stored_input_hash']}\n\n"
            f"Computed output hash: {result['computed_output_hash']}\n"
            f"On-chain output hash: {result['stored_output_hash']}"
        )


# ----------------------------------------------------------------------
# Tampering
# ----------------------------------------------------------------------

def _render_attack_flow(result, on_chain_hash: str, detected: bool) -> None:
    steps = list(result.steps)
    for index, step in enumerate(steps, start=1):
        with st.container(border=True):
            st.markdown(f"**Step {index} — {step.title}**")
            st.caption(step.detail)
    with st.container(border=True):
        st.markdown(f"**Step {len(steps) + 1} — Compare against the blockchain**")
        st.caption(
            "The registry returns the hash written at registration. One altered "
            "byte is enough for SHA-256 to disagree."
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
            "DETECTED -- the tampered hash differs from the on-chain record."
        )
    else:
        st.warning("Hashes match -- attack was not detected (unexpected).")


def _render_tampering(model) -> None:
    st.markdown(
        "Run an attack against a **copy** of this model's local artifact and "
        "watch the hash check catch it. The registered file is never modified."
    )
    model_file = _local_sklearn_path(model)
    if model_file is None:
        st.info(
            f"No `.joblib` file found for {model.model_name} "
            f"v{model.model_version} in `{Config.MODELS_DIR}`. Weight poisoning "
            "and backdoors need an sklearn artifact; Hugging Face models are "
            "covered by the Integrity tab (recompute / bit-level mismatch)."
        )
        return

    st.caption(f"Model file: `{model_file.name}`")
    train_params = parse_onchain_params(model.training_params) or {}
    train_dataset = train_params.get("dataset", "imdb")
    text_column = train_params.get("text_column", "text")
    label_column = train_params.get("label_column", "label")
    available_attacks = TamperingSimulator().supported_attacks(str(model_file))
    attack = st.selectbox(
        "Attack type",
        available_attacks,
        help=(
            "Weight poisoning -- perturbs classifier parameters (~10%).  \n"
            "Backdoor injection -- shifts the decision boundary.  \n"
            "Bit-flip -- randomly corrupts bytes in the raw file."
        ),
    )
    measure_accuracy = st.checkbox(
        "Also measure the accuracy impact",
        value=False,
        help=f"Scores both models on 200 `{train_dataset}` samples.",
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
                    st.caption(f"Could not evaluate accuracy: {friendly_error(exc)}")
            status.update(label="Attack simulated", state="complete", expanded=False)

        on_chain_hash = normalize_hash(model.model_hash)
        detected = on_chain_hash != result.tampered_hash.lower()
        st.session_state[_TAMPERING_RESULT] = {
            "model_id": int(model.model_id),
            "model_file": model_file.name,
            "on_chain_hash": on_chain_hash,
            "detected": detected,
            "result": result,
        }
        queue_automatic_audit(
            model_id=int(model.model_id),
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
    if not state or int(state.get("model_id") or 0) != int(model.model_id):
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
            "Accuracy (tampered)",
            f"{result.accuracy_after:.2%}",
            delta=f"{result.accuracy_after - result.accuracy_before:+.2%}",
            delta_color="inverse",
        )
