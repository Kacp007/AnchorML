"""Benchmarks -- synthetic measurements and real training inspection."""

import bootstrap  # noqa: F401  -- sets sys.path (backend + frontend)

import streamlit as st

from benchmark import Benchmark, capture_hardware
from inference import InferenceService
from provenance.manifest import manifest_matches_hash, read_manifest
from training.benchmark import read_training_telemetry
from training.params_store import (
    diff_params,
    parse_onchain_params,
    read_params_snapshot,
)
from components import charts
from components.audit import queue_automatic_audit, render_automatic_audit_status
from components.ui import (
    format_accuracy,
    format_timestamp,
    friendly_error,
    get_bc,
    get_operator_bc,
    node_status,
    page_header,
    param_comparison,
    persistent_tabs,
    section,
    short_hash,
)


# Benchmark output is kept in session state: the runs send real transactions,
# so leaving the page must not throw the numbers away.
_BENCHMARK_KEY = "general_benchmark_results"


def _format_duration(value) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    if value < 1000:
        return f"{value:,.1f} ms"
    seconds = value / 1000
    if seconds < 60:
        return f"{seconds:,.2f} s"
    return f"{seconds / 60:,.2f} min"


@st.cache_data(ttl=600, show_spinner=False)
def _host_environment() -> dict:
    """Probing torch/psutil is slow, and the host does not change mid-session."""
    return capture_hardware()


def _run_general_benchmark(iterations: int, run_inference: bool) -> dict:
    """Execute every benchmark and return plain dicts ready for the charts."""
    bc = get_operator_bc()
    if not node_status(bc):
        return {}

    inf = InferenceService(blockchain_service=bc) if run_inference else None
    bench = Benchmark(blockchain_service=bc, inference_service=inf, iterations=iterations)
    progress = st.progress(0.0)
    steps = 6 if run_inference else 4
    done = 0

    def tick() -> None:
        nonlocal done
        done += 1
        progress.progress(min(done / steps, 1.0))

    with st.status("Running benchmarks…", expanded=True) as status:
        status.write("Hashing throughput…")
        results = {"hashing": [r.as_dict() for r in bench.bench_hashing()]}
        tick()

        status.write("Blockchain register + write latency / gas…")
        results["register"] = bench.bench_blockchain_register().as_dict()
        results["store"] = bench.bench_blockchain_store().as_dict()
        tick()

        status.write("Blockchain read latency…")
        results["read"] = bench.bench_blockchain_read().as_dict()
        tick()

        status.write("Scalability…")
        results["scalability"] = [r.as_dict() for r in bench.bench_scalability()]
        tick()

        if run_inference:
            status.write("AI inference latency…")
            results["inference"] = bench.bench_inference().as_dict()
            tick()
            status.write("End-to-end pipeline…")
            results["end_to_end"] = bench.bench_e2e().as_dict()
            tick()

        # Store before the final UI calls: leaving the page aborts the script,
        # and these numbers cost real transactions to produce.
        st.session_state[_BENCHMARK_KEY] = results
        progress.progress(1.0)
        status.update(label="Benchmarks complete", state="complete", expanded=False)
    return results


def _render_general_results(results: dict) -> None:
    section("Hashing throughput", "SHA-256 time for increasing data sizes.")
    st.altair_chart(
        charts.hashing_throughput_chart(results["hashing"]), width="stretch"
    )

    section("Blockchain gas cost", "Gas consumed by each on-chain write.")
    reg_d, store_d = results["register"], results["store"]
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("register gas", f"{reg_d.get('avg_gas', 0):,.0f}")
    g2.metric("register cost", f"{reg_d.get('avg_cost_gwei', 0):.4f} gwei")
    g3.metric("store gas", f"{store_d.get('avg_gas', 0):,.0f}")
    g4.metric("store cost", f"{store_d.get('avg_cost_gwei', 0):.4f} gwei")
    st.altair_chart(charts.gas_comparison_chart([reg_d, store_d]), width="stretch")

    section("Blockchain latency", "Write transactions are mined; reads are free.")
    c1, c2 = st.columns(2)
    with c1:
        st.altair_chart(
            charts.latency_percentiles_chart(store_d, "Write (storeRecord)"),
            width="stretch",
        )
    with c2:
        st.altair_chart(
            charts.latency_percentiles_chart(results["read"], "Read (getRecord)"),
            width="stretch",
        )

    section("Scalability", "Total time and gas as batch size grows.")
    st.altair_chart(
        charts.scalability_chart(results["scalability"]), width="stretch"
    )

    if "inference" in results and "end_to_end" in results:
        section("Inference and end-to-end", "Model latency and the full pipeline.")
        c1, c2 = st.columns(2)
        with c1:
            st.altair_chart(
                charts.latency_percentiles_chart(results["inference"], "Inference"),
                width="stretch",
            )
        with c2:
            st.altair_chart(
                charts.latency_percentiles_chart(results["end_to_end"], "End-to-end"),
                width="stretch",
            )


def _render_general_benchmark() -> None:
    with st.expander("Host environment", expanded=False):
        hw = _host_environment()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("CPU cores", hw.get("cpu_cores", "?"))
        c2.metric("RAM (GB)", hw.get("ram_gb", "?"))
        c3.metric("GPU", hw.get("gpu") or "none")
        c4.metric("torch", hw.get("torch") or "n/a")
        st.caption(f"{hw.get('cpu', '')} · {hw.get('platform', '')}")

    col_a, col_b = st.columns([3, 2])
    with col_a:
        iterations = st.slider(
            "Iterations per benchmark",
            min_value=5,
            max_value=100,
            value=20,
            step=5,
            help="More iterations give more reliable averages but take longer.",
        )
    with col_b:
        run_inference = st.checkbox(
            "Include AI inference",
            value=False,
            help="Inference loads a model (first run downloads weights) and is slow. "
            "Leave off to benchmark only hashing and the blockchain.",
        )

    st.caption(
        "Running benchmarks sends real transactions, writing throwaway "
        "`benchmark`-type models and inference records to the chain. Repeated "
        "writes use the local operator account (#0) to avoid a MetaMask popup "
        "per iteration."
    )

    if st.button("Run benchmarks", type="primary"):
        st.session_state.pop(_BENCHMARK_KEY, None)
        try:
            _run_general_benchmark(iterations, run_inference)
        except Exception as exc:
            st.error(friendly_error(exc))

    results = st.session_state.get(_BENCHMARK_KEY)
    if results:
        _render_general_results(results)


def _render_training_performance(telemetry: dict | None) -> None:
    section(
        "Actual training performance",
        "Measurements captured during this specific training and registration.",
    )
    if not telemetry:
        st.info(
            "Performance telemetry is unavailable for this historical training. "
            "It was registered before per-training measurements were introduced; "
            "the on-chain and provenance data below are still available."
        )
        return

    training = telemetry.get("training") or {}
    registration = telemetry.get("registration") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training time", _format_duration(training.get("total_ms")))
    c2.metric("Registration time", _format_duration(registration.get("total_ms")))
    gas_used = registration.get("gas_used")
    c3.metric("Registration gas", f"{gas_used:,.0f}" if gas_used is not None else "n/a")
    cost_eth = registration.get("tx_cost_eth")
    c4.metric(
        "Transaction cost",
        f"{cost_eth:.10f} ETH" if isinstance(cost_eth, (int, float)) else "n/a",
    )

    st.altair_chart(
        charts.training_operation_chart(telemetry),
        width="stretch",
    )

    if registration:
        gas_chart_value = {
            "name": "registerModel",
            "avg_gas": gas_used or 0,
        }
        if gas_used:
            st.altair_chart(
                charts.gas_comparison_chart([gas_chart_value]),
                width="stretch",
            )
        with st.expander("Registration transaction details"):
            st.json(registration)
    else:
        st.warning(
            "The training measurement exists, but no completed on-chain "
            "registration receipt was recorded."
        )

    started_at = training.get("started_at")
    completed_at = training.get("completed_at")
    if started_at or completed_at:
        st.caption(f"Started: {started_at or 'n/a'} · Completed: {completed_at or 'n/a'}")


def _render_training_inspection() -> None:
    section(
        "Inspect a training by hash",
        "Paste a model, provenance, or dataset hash from a real training run to "
        "view its measured performance, on-chain registration, and provenance.",
    )

    hash_query = st.text_input(
        "Training / model hash",
        placeholder="64-character SHA-256 hash",
        help="Matches model_hash, provenance_hash, or dataset_hash. Case-insensitive.",
    )
    inspect_clicked = st.button(
        "Inspect training",
        type="primary",
        disabled=not hash_query.strip(),
    )
    if inspect_clicked:
        st.session_state["inspected_training_hash"] = hash_query.strip()

    inspection_hash = st.session_state.get("inspected_training_hash", "")
    if not inspection_hash:
        return

    try:
        bc = get_bc()
    except Exception as exc:
        st.error(friendly_error(exc))
        return

    with st.spinner("Searching the chain for a matching model…"):
        model = bc.find_model_by_hash(inspection_hash)

    if not model:
        st.warning(
            "No registered model matches that hash. Make sure the model was "
            "registered on-chain and that the node still has the record."
        )
        return

    telemetry = read_training_telemetry(model.model_hash)
    _render_training_performance(telemetry)

    section("Training record", "On-chain identity and model quality.")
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

    st.markdown("**Training parameters**")
    registered = parse_onchain_params(model.training_params)
    snapshot = read_params_snapshot(model.model_hash)
    local = (snapshot or {}).get("training_params")
    if registered and local:
        param_comparison(
            diff_params(registered, local), "On-chain record", "Local snapshot"
        )
    elif registered:
        st.caption("Registered on-chain (no local snapshot found for this hash).")
        st.json(registered)
    else:
        st.text(model.training_params or "(none)")

    manifest = read_manifest(model.metadata_uri)
    manifest_ok = (
        manifest_matches_hash(manifest, model.provenance_hash)
        if manifest
        else None
    )
    if manifest:
        if manifest_ok:
            st.success(
                "Off-chain manifest found and its hash matches the chain "
                "(untampered)."
            )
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
    else:
        st.info(
            "No local manifest is available for this model. It may have been "
            "trained elsewhere or pushed only to the Hub."
        )

    try:
        audit_ids = bc.get_audits_by_model(model.model_id)
    except Exception:
        audit_ids = []
    if audit_ids:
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
            # The stored result is a full JSON report; it is unreadable inside a
            # table cell, so it gets its own place.
            with st.expander("Audit reports (as written on-chain)"):
                st.json(reports)

    if inspect_clicked:
        queue_automatic_audit(
            model_id=int(model.model_id),
            operation="training-inspection",
            passed=manifest_ok is not False,
            details={
                "query_hash": inspection_hash,
                "matched_model_hash": model.model_hash,
                "matched_dataset_hash": model.dataset_hash,
                "matched_provenance_hash": model.provenance_hash,
                "manifest_available": bool(manifest),
                "manifest_hash_matches": manifest_ok,
                "performance_telemetry_available": bool(telemetry),
            },
        )


page_header(
    "Benchmarks",
    "Run repeatable system-wide measurements or inspect the real performance "
    "and blockchain cost of one concrete training.",
)
render_automatic_audit_status()

_TABS = ["General benchmark", "Training benchmark inspection"]
choice = persistent_tabs("benchmark_tab", _TABS)
st.divider()

if choice == _TABS[0]:
    _render_general_benchmark()
else:
    _render_training_inspection()
