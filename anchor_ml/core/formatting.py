"""Presentation rules shared by the Streamlit UI and the CLI.

Both surfaces show the same on-chain values, so the conventions for rendering
them (what an accuracy of zero means, how a timestamp is displayed) live here
rather than being restated -- and drifting -- in each.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional


def format_accuracy(basis_points: int) -> str:
    """Render an on-chain accuracy, which is stored as ``accuracy * 10000``.

    Generative models (seq2seq, causal-LM) have no accuracy and register 0;
    showing ``n/a`` avoids reading that as a model that gets everything wrong.
    """
    try:
        points = int(basis_points)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if points <= 0 else f"{points / 100:.2f}%"


def format_timestamp(ts: Optional[int], fmt: str = "%Y-%m-%d %H:%M") -> str:
    """Format a Unix timestamp as UTC. Returns ``-`` for a falsy timestamp."""
    if not ts:
        return "-"
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime(fmt)


def format_duration_ms(value) -> str:
    """Render a millisecond duration as ms, seconds, or minutes."""
    if not isinstance(value, (int, float)):
        return "n/a"
    if value < 1000:
        return f"{value:,.1f} ms"
    seconds = value / 1000
    if seconds < 60:
        return f"{seconds:,.2f} s"
    return f"{seconds / 60:,.2f} min"
