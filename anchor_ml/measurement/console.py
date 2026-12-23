"""
The command-line flow of a measurement run (``anchor-ml measure run``).

Preflight and cost estimate, then either the dry-run network description or,
after confirmation on public networks, the run itself and a short summary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

from anchor_ml.measurement.runner import DRIFT, REPETITION, Runner


def _pm(row) -> str:
    """``mean ± sd`` of a summary row, as rounded in the CSV."""
    if row["mean"] in (None, ""):
        return ""
    return f"{row['mean']} ± {row['sd'] if row['sd'] not in (None, '') else 0}"

CONFIRM = ("y", "yes", "t", "tak")


def runner_options(
    ctx,
    *,
    seed: Optional[int] = None,
    out_dir: Optional[Path] = None,
    no_finality: bool = False,
    finality_timeout: Optional[float] = None,
    inclusion_timeout: Optional[float] = None,
    network_nodes: Optional[str] = None,
    network_nodes_source: Optional[str] = None,
    block_sample: int = 100,
    no_snapshot: bool = False,
) -> dict:
    """Runner keyword arguments from the shared run options of ``anchor-ml measure run``."""
    return dict(
        seed=seed,
        results=ctx.results.in_dir(out_dir) if out_dir else ctx.results,
        track_finality=not no_finality,
        finality_timeout_s=finality_timeout,
        inclusion_timeout_s=inclusion_timeout,
        network_nodes=network_nodes,
        network_nodes_source=network_nodes_source,
        block_sample=block_sample,
        evm_snapshots=not no_snapshot,
    )


def execute(
    runner: Runner,
    *,
    dry_run: bool,
    assume_yes: bool,
    highlight: Sequence[str] = ("gas_used", "inclusion_ms", "finality_ms"),
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
) -> int:
    """Preflight, then dry run or run. Returns the process exit code."""
    ctx = runner.bc.ctx
    profile = runner.profile
    if not runner.scenario.uses_chain:
        return _execute_local(runner, dry_run=dry_run, highlight=highlight, out=out)
    try:
        pre = runner.preflight()
    except Exception as exc:
        out(f"Preflight failed: {ctx.redact(exc)}")
        return 1
    subject = f" [{runner.scenario.subject}]" if runner.scenario.subject else ""
    out(f"Scenario: {runner.scenario.key}{subject}  run {runner.run_id}  "
        f"{runner.repetitions} repetitions  seed {runner.seed}")
    out(f"Account: {pre['account']}  balance {pre['balance_eth']:.6f} ETH")
    out(f"Gas estimate per tx: {pre['gas_estimate']}")
    out(f"Transactions: {pre['tx_count']}; expected cost ~{pre['expected_cost_eth']:.6f} ETH, "
        f"upper bound {pre['max_cost_eth']:.6f} ETH")
    if not pre["sufficient_balance"]:
        out("WARNING: balance is below the upper-bound cost estimate.")

    if dry_run:
        out("\nNetwork description:")
        for key, value in runner.describe_network().items():
            out(f"  {key:22} {value}")
        target = runner.results.directory if runner.results else "(not written)"
        out(f"\nResults would go to {target}")
        return 0

    if profile.is_public and not runner.network_options.get("network_nodes"):
        out("Note: --network-nodes not given; the CSV will say 'n/a'. The "
            "network's node count is not available over JSON-RPC.")
    if profile.is_public and not assume_yes:
        if ask("Send the transactions now? [y/N] ").strip().lower() not in CONFIRM:
            out("Cancelled.")
            return 0

    return _report(runner.run(), highlight, out)


def _execute_local(runner: Runner, *, dry_run: bool, highlight: Sequence[str],
                   out: Callable[[str], None]) -> int:
    """A scenario that never talks to the chain: no preflight, no confirmation."""
    subject = f" [{runner.scenario.subject}]" if runner.scenario.subject else ""
    out(f"Scenario: {runner.scenario.key}{subject}  run {runner.run_id}  "
        f"{runner.repetitions} repetitions  seed {runner.seed}")
    out("Local measurement: no chain access, no transactions.")
    if dry_run:
        out("\nCells:")
        for cell in runner.scenario.cells():
            out(f"  {cell.label}")
        target = runner.results.directory if runner.results else "(not written)"
        out(f"\nResults would go to {target}")
        return 0
    # The chain highlights (gas, inclusion, finality) never occur here.
    own = tuple(metric.name for metric in runner.scenario.metrics)
    return _report(runner.run(), tuple(highlight) + own, out)


def _report(result, highlight: Sequence[str], out: Callable[[str], None]) -> int:
    out("")
    if result.aborted:
        out(f"Run aborted: {result.aborted}")
    if result.finality_timeout:
        out(f"Incomplete: {result.finality_timeout}")
    for row in result.summary:
        label = row["param"] if int(row["k"] or 1) == 1 else f"{row['param']} k={row['k']}"
        if row.get("subject") and row.get("scenario") == "hashing":
            label = f"{row['subject'][:24]} {row['param']}"
        if row["level"] == DRIFT:
            slope = f"{_pm(row)} ms per 1,000 stored records" if _pm(row) else row["note"]
            out(f"  {label:20} {'drift':18} n={row['n']:<3} {slope}")
        elif row["level"] == REPETITION or row["metric"] in highlight:
            out(f"  {label:20} {row['metric']:18} n={row['n']:<3} "
                f"{_pm(row):>28}  median {row['median']}  p95 {row['p95']}")
    out(f"\nRaw:         {result.raw_path}")
    if result.repetitions_path:
        out(f"Repetitions: {result.repetitions_path}")
    out(f"Summary:     {result.summary_path}")
    if result.run_path:
        out(f"Run:         {result.run_path}")
    if result.cumulative_path:
        out(f"Cumulative:  {result.cumulative_path}")
    elif result.incomplete:
        out("Cumulative:  not updated (incomplete runs are never appended)")
    return 1 if result.incomplete else 0
