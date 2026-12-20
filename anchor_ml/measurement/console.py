"""
The command-line flow shared by the measurement scripts.

Preflight and cost estimate, then either the dry-run network description or,
after confirmation on public networks, the run itself and a short summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Sequence

from anchor_ml.measurement.runner import REPETITION, Runner

CONFIRM = ("y", "yes", "t", "tak")


def add_run_arguments(p: argparse.ArgumentParser) -> None:
    """Options every measurement script accepts."""
    p.add_argument("--no-finality", action="store_true",
                   help="skip safe/finalized tracking (inclusion only)")
    p.add_argument("--finality-timeout", type=float, default=None,
                   help="seconds to wait for the last tx to finalize "
                        "(default FINALITY_TIMEOUT, 1800)")
    p.add_argument("--inclusion-timeout", type=float, default=None,
                   help="seconds to wait for each tx's inclusion "
                        "(default TX_RECEIPT_TIMEOUT)")
    p.add_argument("--network-nodes", default=None,
                   help="node count of the whole network (not available via RPC)")
    p.add_argument("--network-nodes-source", default=None,
                   help="where --network-nodes comes from (crawler, docs, date)")
    p.add_argument("--block-sample", type=int, default=100,
                   help="recent blocks the average block time is taken over")
    p.add_argument("--seed", type=int, default=None,
                   help="seed of the cell order (default: random, recorded in the CSV)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="output directory (default benchmark-results/<network>)")
    p.add_argument("--dry-run", action="store_true",
                   help="preflight, network description and cost estimate only")
    p.add_argument("-y", "--yes", action="store_true",
                   help="do not ask for confirmation before spending testnet ETH")


def runner_options(args: argparse.Namespace, ctx) -> dict:
    """Runner keyword arguments from the options of :func:`add_run_arguments`."""
    return dict(
        seed=args.seed,
        results=ctx.results.in_dir(args.out_dir) if args.out_dir else ctx.results,
        track_finality=not args.no_finality,
        finality_timeout_s=args.finality_timeout,
        inclusion_timeout_s=args.inclusion_timeout,
        network_nodes=args.network_nodes,
        network_nodes_source=args.network_nodes_source,
        block_sample=args.block_sample,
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

    result = runner.run()
    out("")
    if result.aborted:
        out(f"Run aborted: {result.aborted}")
    if result.finality_timeout:
        out(f"Incomplete: {result.finality_timeout}")
    for row in result.summary:
        if row["level"] == REPETITION or row["metric"] in highlight:
            label = row["param"] if int(row["k"] or 1) == 1 else f"{row['param']} k={row['k']}"
            out(f"  {label:20} {row['metric']:18} n={row['n']:<3} "
                f"{row['mean_pm_sd']:>28}  median {row['median']}  p95 {row['p95']}")
    out(f"\nRaw:         {result.raw_path}")
    if result.repetitions_path:
        out(f"Repetitions: {result.repetitions_path}")
    out(f"Summary:     {result.summary_path}")
    if result.cumulative_path:
        out(f"Cumulative:  {result.cumulative_path}")
    elif result.incomplete:
        out("Cumulative:  not updated (incomplete runs are never appended)")
    return 1 if result.incomplete else 0
