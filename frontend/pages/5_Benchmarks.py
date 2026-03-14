"""Benchmarks -- run and display performance measurements."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "backend"))

import streamlit as st
import pandas as pd

from benchmark import Benchmark
from blockchain_service import BlockchainService
from inference_service import InferenceService

st.set_page_config(page_title="Benchmarks", layout="wide")
st.title("Performance Benchmarks")

iterations = st.slider("Iterations per benchmark", min_value=5, max_value=100, value=20, step=5)

if st.button("Run Benchmarks", type="primary"):
    try:
        bc = BlockchainService()
        inf = InferenceService(blockchain_service=bc)
    except Exception as e:
        st.error(f"Service init failed: {e}")
        st.stop()

    bench = Benchmark(blockchain_service=bc, inference_service=inf, iterations=iterations)

    # ---- Hashing ----
    with st.spinner("Benchmarking hashing..."):
        hash_results = bench.bench_hashing()
    st.subheader("Hashing Throughput")
    df_hash = pd.DataFrame([r.as_dict() for r in hash_results])
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(df_hash[["name", "avg_ms", "median_ms", "p95_ms", "p99_ms"]], use_container_width=True)
    with col2:
        st.bar_chart(df_hash.set_index("name")["avg_ms"])

    # ---- Blockchain store ----
    with st.spinner("Benchmarking blockchain store..."):
        store_result = bench.bench_blockchain_store()
    st.subheader("Blockchain Store Latency")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg", f"{store_result.avg_ms:.1f} ms")
    col2.metric("Median", f"{store_result.median_ms:.1f} ms")
    col3.metric("P95", f"{store_result.p95_ms:.1f} ms")
    col4.metric("P99", f"{store_result.p99_ms:.1f} ms")

    # ---- Blockchain read ----
    with st.spinner("Benchmarking blockchain read..."):
        read_result = bench.bench_blockchain_read()
    st.subheader("Blockchain Read Latency")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg", f"{read_result.avg_ms:.1f} ms")
    col2.metric("Median", f"{read_result.median_ms:.1f} ms")
    col3.metric("P95", f"{read_result.p95_ms:.1f} ms")
    col4.metric("P99", f"{read_result.p99_ms:.1f} ms")

    # ---- Inference ----
    with st.spinner("Benchmarking inference (this may take a while)..."):
        inf_result = bench.bench_inference()
    st.subheader("Inference Latency")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg", f"{inf_result.avg_ms:.1f} ms")
    col2.metric("Median", f"{inf_result.median_ms:.1f} ms")
    col3.metric("P95", f"{inf_result.p95_ms:.1f} ms")
    col4.metric("P99", f"{inf_result.p99_ms:.1f} ms")

    # ---- End-to-end ----
    with st.spinner("Benchmarking end-to-end pipeline..."):
        e2e_result = bench.bench_e2e()
    st.subheader("End-to-End Pipeline")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Avg", f"{e2e_result.avg_ms:.1f} ms")
    col2.metric("Median", f"{e2e_result.median_ms:.1f} ms")
    col3.metric("P95", f"{e2e_result.p95_ms:.1f} ms")
    col4.metric("P99", f"{e2e_result.p99_ms:.1f} ms")

    # ---- Scalability ----
    with st.spinner("Running scalability test..."):
        scale_results = bench.bench_scalability()
    st.subheader("Scalability")
    df_scale = pd.DataFrame([r.as_dict() for r in scale_results])
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(df_scale[["batch_size", "total_ms"]], use_container_width=True)
    with col2:
        st.line_chart(df_scale.set_index("batch_size")["total_ms"])

    st.success("All benchmarks complete.")
