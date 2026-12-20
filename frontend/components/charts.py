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
