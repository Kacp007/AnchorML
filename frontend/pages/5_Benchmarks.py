"""Benchmarks -- run and display performance measurements with gas + charts."""

import sys
from pathlib import Path

_FRONTEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_FRONTEND_DIR.parent / "backend"))
sys.path.insert(0, str(_FRONTEND_DIR))

import streamlit as st

from benchmark import Benchmark, capture_hardware
from blockchain_service import BlockchainService
from inference import InferenceService
from components import charts
from components.ui import friendly_error, node_status, page_header, section

page_header(
    "Benchmarks",
    "Measure how fast each part of the system works: hashing, blockchain "
    "read/write (with gas cost), AI inference, and the full pipeline. Results "
    "include the hardware they were produced on, so they are reproducible.",
)

with st.expander("Host environment", expanded=False):
    hw = capture_hardware()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CPU cores", hw.get("cpu_cores", "?"))
    c2.metric("RAM (GB)", hw.get("ram_gb", "?"))
    c3.metric("GPU", hw.get("gpu") or "none")
    c4.metric("torch", hw.get("torch") or "n/a")
    st.caption(f"{hw.get('cpu', '')} · {hw.get('platform', '')}")

col_a, col_b = st.columns([3, 2])
with col_a:
    iterations = st.slider(
        "Iterations per benchmark", min_value=5, max_value=100, value=20, step=5,
        help="More iterations give more reliable averages but take longer.",
    )
with col_b:
    run_inference = st.checkbox(
        "Include AI inference", value=False,
        help="Inference loads a model (first run downloads weights) and is slow. "
        "Leave off to benchmark only hashing and the blockchain.",
    )

if st.button("Run benchmarks", type="primary"):
    try:
        bc = BlockchainService()
        inf = InferenceService(blockchain_service=bc) if run_inference else None
    except Exception as e:
        st.error(friendly_error(e))
        st.stop()

    if not node_status(bc):
        st.stop()

    bench = Benchmark(blockchain_service=bc, inference_service=inf, iterations=iterations)
    progress = st.progress(0.0)
    steps = 6 if run_inference else 4
    done = 0

    def _tick():
        global done
        done += 1
        progress.progress(min(done / steps, 1.0))

    with st.status("Running benchmarks…", expanded=True) as status:
        status.write("Hashing throughput…")
        hash_results = bench.bench_hashing()
        _tick()

        status.write("Blockchain register + write latency / gas…")
        register_result = bench.bench_blockchain_register()
        store_result = bench.bench_blockchain_store()
        _tick()

        status.write("Blockchain read latency…")
        read_result = bench.bench_blockchain_read()
        _tick()

        status.write("Scalability…")
        scale_results = bench.bench_scalability()
        _tick()

        inf_result = e2e_result = None
        if run_inference:
            status.write("AI inference latency…")
            inf_result = bench.bench_inference()
            _tick()
            status.write("End-to-end pipeline…")
            e2e_result = bench.bench_e2e()
            _tick()

        progress.progress(1.0)
        status.update(label="Benchmarks complete", state="complete", expanded=False)

    # ---- Hashing ----
    section("Hashing throughput", "SHA-256 time for increasing data sizes.")
    st.altair_chart(
        charts.hashing_throughput_chart([r.as_dict() for r in hash_results]),
        use_container_width=True,
    )

    # ---- Gas ----
    section("Blockchain gas cost", "Gas consumed by each on-chain write.")
    reg_d, store_d = register_result.as_dict(), store_result.as_dict()
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("register gas", f"{reg_d.get('avg_gas', 0):,.0f}")
    g2.metric("register cost", f"{reg_d.get('avg_cost_gwei', 0):.4f} gwei")
    g3.metric("store gas", f"{store_d.get('avg_gas', 0):,.0f}")
    g4.metric("store cost", f"{store_d.get('avg_cost_gwei', 0):.4f} gwei")
    st.altair_chart(charts.gas_comparison_chart([reg_d, store_d]), use_container_width=True)

    # ---- Write/read latency ----
    section("Blockchain latency", "Write transactions are mined; reads are free.")
    c1, c2 = st.columns(2)
    with c1:
        st.altair_chart(
            charts.latency_percentiles_chart(store_d, "Write (storeRecord)"),
            use_container_width=True,
        )
    with c2:
        st.altair_chart(
            charts.latency_percentiles_chart(read_result.as_dict(), "Read (getRecord)"),
            use_container_width=True,
        )

    # ---- Scalability ----
    section("Scalability", "Total time and gas as batch size grows.")
    st.altair_chart(
        charts.scalability_chart([r.as_dict() for r in scale_results]),
        use_container_width=True,
    )

    # ---- Inference ----
    if inf_result and e2e_result:
        section("Inference and end-to-end", "Model latency and the full pipeline.")
        c1, c2 = st.columns(2)
        with c1:
            st.altair_chart(
                charts.latency_percentiles_chart(inf_result.as_dict(), "Inference"),
                use_container_width=True,
            )
        with c2:
            st.altair_chart(
                charts.latency_percentiles_chart(e2e_result.as_dict(), "End-to-end"),
                use_container_width=True,
            )

    st.success("All benchmarks complete.")
