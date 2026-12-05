"""Benchmarks -- synthetic measurements of hashing, chain, and inference."""

import bootstrap  # noqa: F401  -- sets sys.path (backend + frontend)

import streamlit as st

from benchmark import (
    Benchmark,
    capture_hardware,
    write_general_benchmark_results,
)
from core.config import Config
from inference import InferenceService
from components import charts
from components.ui import (
    friendly_error,
    get_operator_bc,
    node_status,
    page_header,
    section,
    server_signing_allowed,
)


_BENCHMARK_KEY = "general_benchmark_results"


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

        st.session_state[_BENCHMARK_KEY] = results
        try:
            write_general_benchmark_results(results)
        except Exception:
            st.caption("Results are shown here but could not be saved for Inspect.")
        progress.progress(1.0)
        status.update(label="Benchmarks complete", state="complete", expanded=False)
    return results


def _render_general_results(results: dict) -> None:
    section("Hashing throughput", "SHA-256 time for increasing in-memory data sizes.")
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


page_header(
    "Benchmarks",
    "Repeatable system-wide measurements: hashing throughput, chain gas and "
    "latency, optional inference. These are a synthetic baseline — inspect a "
    "real training on the Inspect page to compare `registerModel` gas.",
)

with st.expander("Host environment", expanded=False):
    hw = _host_environment()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CPU cores", hw.get("cpu_cores", "?"))
    c2.metric("RAM (GB)", hw.get("ram_gb", "?"))
    c3.metric("GPU", hw.get("gpu") or "none")
    c4.metric("torch", hw.get("torch") or "n/a")
    st.caption(f"{hw.get('cpu', '')} · {hw.get('platform', '')}")

if not server_signing_allowed():
    st.info(
        f"**{Config.PROFILE.display_name} is a public network.** The UI "
        "benchmark would sign every iteration with the server's operator key "
        "(spending its testnet ETH, with the operator as `msg.sender` rather "
        "than your wallet), so it is disabled here. Measure this network "
        "with the transaction matrix from the command line instead:"
    )
    st.code(
        f"python scripts/run_tx_matrix.py --network {Config.NETWORK} --dry-run\n"
        f"python scripts/run_tx_matrix.py --network {Config.NETWORK}",
        language="bash",
    )
    st.caption(
        f"Results land in `benchmark-results/{Config.NETWORK}/` as "
        f"`{Config.NETWORK}_tx_matrix_*.csv`."
    )
    st.stop()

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
    "`benchmark`-type models and inference records to the local chain. To "
    "avoid a MetaMask popup per iteration they are signed by the server's "
    "operator account (`PRIVATE_KEY`, Anvil #0 by default), not by your wallet: `msg.sender` on these "
    "records is the operator. Results are saved for this network so Inspect "
    "can compare a real registration against this baseline."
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
