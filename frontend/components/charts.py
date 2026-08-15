"""
Reusable Altair charts for the benchmark page.

Altair ships with Streamlit, so no extra dependency is required. Each helper
returns a chart object that the caller renders with
``st.altair_chart(..., width="stretch")``.
"""

from __future__ import annotations

from typing import Dict, List

import altair as alt
import pandas as pd


def latency_percentiles_chart(result: Dict, title: str = "Latency") -> alt.Chart:
    """Grouped bar chart of avg / p95 / p99 for a single benchmark result."""
    rows = [
        {"metric": "avg", "ms": result.get("avg_ms", 0)},
        {"metric": "median", "ms": result.get("median_ms", 0)},
        {"metric": "p95", "ms": result.get("p95_ms", 0)},
        {"metric": "p99", "ms": result.get("p99_ms", 0)},
    ]
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df, title=title)
        .mark_bar()
        .encode(
            x=alt.X("metric:N", title="", sort=["avg", "median", "p95", "p99"]),
            y=alt.Y("ms:Q", title="Time (ms)"),
            color=alt.Color("metric:N", legend=None),
            tooltip=[alt.Tooltip("metric:N"), alt.Tooltip("ms:Q", format=".2f", title="ms")],
        )
        .properties(height=260)
    )


def hashing_throughput_chart(results: List[Dict]) -> alt.Chart:
    """Average hashing time across data sizes (log x-axis)."""
    df = pd.DataFrame(results)
    if "size_kb" not in df:
        df["size_kb"] = range(1, len(df) + 1)
    return (
        alt.Chart(df, title="SHA-256 hashing time by data size")
        .mark_line(point=True)
        .encode(
            x=alt.X("size_kb:Q", title="Data size (KB)", scale=alt.Scale(type="log")),
            y=alt.Y("avg_ms:Q", title="Avg time (ms)"),
            tooltip=[
                alt.Tooltip("size_kb:Q", title="KB"),
                alt.Tooltip("avg_ms:Q", format=".4f", title="avg ms"),
                alt.Tooltip("p95_ms:Q", format=".4f", title="p95 ms"),
            ],
        )
        .properties(height=300)
    )


def gas_comparison_chart(results: List[Dict]) -> alt.Chart:
    """Bar chart comparing average gas used per transaction type."""
    rows = [
        {"operation": r["name"], "avg_gas": r.get("avg_gas", 0)}
        for r in results
        if r.get("avg_gas")
    ]
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df, title="Average gas used per transaction")
        .mark_bar()
        .encode(
            x=alt.X("operation:N", title=""),
            y=alt.Y("avg_gas:Q", title="Gas units"),
            color=alt.Color("operation:N", legend=None),
            tooltip=[
                alt.Tooltip("operation:N"),
                alt.Tooltip("avg_gas:Q", format=",.0f", title="avg gas"),
            ],
        )
        .properties(height=300)
    )


def training_operation_chart(telemetry: Dict) -> alt.Chart:
    """Compare real training and registration operation durations."""
    training = telemetry.get("training") or {}
    registration = telemetry.get("registration") or {}
    candidates = [
        ("Training (total)", training.get("total_ms")),
        ("Registration (total)", registration.get("total_ms")),
        ("Transaction signing", registration.get("sign_ms")),
        ("Transaction submit", registration.get("submit_ms")),
        ("Block mining", registration.get("mined_ms")),
    ]
    rows = [
        {"operation": operation, "ms": float(duration)}
        for operation, duration in candidates
        if isinstance(duration, (int, float)) and duration > 0
    ]
    df = pd.DataFrame(rows, columns=["operation", "ms"])
    return (
        alt.Chart(df, title="Actual operation times")
        .mark_bar()
        .encode(
            x=alt.X("operation:N", title="", sort=None),
            y=alt.Y("ms:Q", title="Time (ms)"),
            color=alt.Color("operation:N", legend=None),
            tooltip=[
                alt.Tooltip("operation:N"),
                alt.Tooltip("ms:Q", format=",.2f", title="ms"),
            ],
        )
        .properties(height=300)
    )


def scalability_chart(results: List[Dict]) -> alt.Chart:
    """Total time and total gas as batch size grows."""
    df = pd.DataFrame(results)
    base = alt.Chart(df).encode(
        x=alt.X("batch_size:Q", title="Batch size (records)")
    )
    line_time = base.mark_line(point=True, color="#4c78a8").encode(
        y=alt.Y("total_ms:Q", title="Total time (ms)"),
        tooltip=[
            alt.Tooltip("batch_size:Q", title="batch"),
            alt.Tooltip("total_ms:Q", format=".1f", title="total ms"),
        ],
    )
    if "total_gas" in df and df["total_gas"].fillna(0).sum() > 0:
        line_gas = base.mark_line(point=True, color="#f58518", strokeDash=[4, 4]).encode(
            y=alt.Y("total_gas:Q", title="Total gas", axis=alt.Axis(titleColor="#f58518")),
            tooltip=[
                alt.Tooltip("batch_size:Q", title="batch"),
                alt.Tooltip("total_gas:Q", format=",.0f", title="total gas"),
            ],
        )
        return alt.layer(line_time, line_gas).resolve_scale(y="independent").properties(
            title="Scalability: time and gas vs batch size", height=320
        )
    return line_time.properties(title="Scalability: time vs batch size", height=320)


def named_bar_chart(
    rows: List[Dict],
    *,
    title: str,
    value_title: str,
    category_key: str = "label",
    value_key: str = "value",
) -> alt.Chart:
    """Simple labelled bar chart used for synthetic-vs-actual comparisons."""
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df, title=title)
        .mark_bar()
        .encode(
            x=alt.X(f"{category_key}:N", title=""),
            y=alt.Y(f"{value_key}:Q", title=value_title),
            color=alt.Color(f"{category_key}:N", legend=None),
            tooltip=[
                alt.Tooltip(f"{category_key}:N"),
                alt.Tooltip(f"{value_key}:Q", format=",.2f", title=value_title),
            ],
        )
        .properties(height=260)
    )
