"""Measurement commands: ``measure list`` and ``measure run SCENARIO``.

Every scenario runs on the shared harness (``anchor_ml.measurement``): seeded
cell order, warm-up, transaction probe with finality tracking, one summary
schema, CSV output in ``benchmark-results/<network>/``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import click

from anchor_ml.cli import app
from anchor_ml.cli.app import cli


def _int_list(_ctx, _param, text: Optional[str]) -> Optional[List[int]]:
    if text is None:
        return None
    try:
        values = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise click.BadParameter(f"expected a comma list of integers, got {text!r}")
    if not values or min(values) < 1:
        raise click.BadParameter("sizes must be positive integers")
    return values


def _name_list(_ctx, _param, text: Optional[str]) -> Optional[List[str]]:
    if text is None:
        return None
    return [part.strip() for part in text.split(",") if part.strip()]


@cli.group()
def measure():
    """Measurement scenarios (XI-XIV) -> CSV in benchmark-results/<network>/."""


@measure.command("list")
def list_scenarios():
    """List the scenarios and what they measure."""
    from anchor_ml.measurement.registry import load

    for key, entry in sorted(load().items()):
        click.echo(f"  {key:12} {entry.description}")


@measure.command("run")
@click.argument("scenario")
@click.option("--reps", type=click.IntRange(min=1), default=None,
              help="Repetitions of every cell (default: the scenario's).")
@click.option("--k", "ks", callback=_int_list, default=None,
              help="Comma list of sizes, e.g. 1,10,100,1000 (default: the scenario's; "
                   "hashing: synthetic file sizes in MiB).")
@click.option("--artifact", "artifacts", type=click.Path(path_type=Path), multiple=True,
              help="Model artifact path, relative to the repo root (repeatable; "
                   "overhead runs once per artifact, hashing measures each).")
@click.option("--model-id", type=int, default=None,
              help="Existing model id to refer to (default: register one).")
@click.option("--ops", callback=_name_list, default=None,
              help="tx_matrix only: comma list of register,store (default both).")
@click.option("--warmup", type=click.IntRange(min=0), default=None,
              help="Unmeasured warm-up runs (default: the scenario's; per operation in tx_matrix).")
@click.option("--seed", type=int, default=None,
              help="Seed of the cell order (default: random, recorded in the CSV).")
@click.option("--no-finality", is_flag=True, help="Skip safe/finalized tracking (inclusion only).")
@click.option("--finality-timeout", type=float, default=None,
              help="Seconds to wait for the last tx to finalize (default FINALITY_TIMEOUT, 1800).")
@click.option("--inclusion-timeout", type=float, default=None,
              help="Seconds to wait for each tx's inclusion (default TX_RECEIPT_TIMEOUT).")
@click.option("--network-nodes", default=None,
              help="Node count of the whole network (not available via RPC).")
@click.option("--network-nodes-source", default=None,
              help="Where --network-nodes comes from (crawler, docs, date).")
@click.option("--block-sample", type=int, default=100,
              help="Recent blocks the average block time is taken over.")
@click.option("--no-snapshot", is_flag=True,
              help="Do not revert to an EVM snapshot before every cell visit (bench only; "
                   "the chain state then grows over the run).")
@click.option("--out-dir", type=click.Path(path_type=Path), default=None,
              help="Output directory (default benchmark-results/<network>).")
@click.option("--purge", type=click.Choice(["file", "standby"]), default="file",
              help="hashing only: how a cold read evicts the files from the page cache "
                   "(standby: whole standby list, Windows, elevated shell).")
@click.option("--dry-run", is_flag=True,
              help="Preflight, network description and cost estimate only.")
@click.option("-y", "--yes", is_flag=True,
              help="Do not ask for confirmation before spending testnet ETH.")
@click.pass_obj
def run(obj, scenario, reps, ks, artifacts, model_id, ops, warmup, seed, no_finality,
        finality_timeout, inclusion_timeout, network_nodes, network_nodes_source,
        block_sample, no_snapshot, purge, out_dir, dry_run, yes):
    """Run SCENARIO (see `anchor-ml measure list`)."""
    from anchor_ml.core.context import DeploymentError
    from anchor_ml.measurement.console import execute, runner_options
    from anchor_ml.measurement.preflight import check_inference_store
    from anchor_ml.measurement.registry import ScenarioOptions, load
    from anchor_ml.measurement.runner import Runner

    if not obj["verbose"]:
        # Per-transaction INFO logs would drown the run's own output.
        logging.getLogger().setLevel(logging.WARNING)
    scenarios = load()
    if scenario not in scenarios:
        raise click.BadParameter(f"choose from {', '.join(sorted(scenarios))}",
                                 param_hint="SCENARIO")
    ctx = obj["context"]
    try:
        bc = app.blockchain()
    except (ValueError, DeploymentError) as exc:
        raise click.ClickException(f"Cannot use {ctx.profile.key}: {ctx.redact(exc)}")
    options = ScenarioOptions(ks=ks, artifacts=list(artifacts), model_id=model_id, ops=ops,
                              purge=purge)
    try:
        built = scenarios[scenario].build(bc, options)
    except (ValueError, OSError) as exc:
        raise click.ClickException(f"Cannot set up {scenario}: {ctx.redact(exc)}")
    # Some scenarios run once per artifact: one run (and file set) each.
    runs = built if isinstance(built, list) else [built]
    if any(item.uses_chain for item in runs):
        try:
            check_inference_store(bc)
        except Exception as exc:
            raise click.ClickException(ctx.redact(exc))
    shared = runner_options(
        ctx, seed=seed, out_dir=out_dir, no_finality=no_finality,
        finality_timeout=finality_timeout, inclusion_timeout=inclusion_timeout,
        network_nodes=network_nodes, network_nodes_source=network_nodes_source,
        block_sample=block_sample, no_snapshot=no_snapshot)
    code = 0
    for i, item in enumerate(runs):
        if warmup is not None:
            item.warmup_runs = warmup
        if len(runs) > 1:
            click.echo()
            click.echo(f"=== Run {i + 1}/{len(runs)}: {item.subject} ===")
        runner = Runner(bc, item, repetitions=reps, **shared)
        code = execute(runner, dry_run=dry_run, assume_yes=yes) or code
    raise SystemExit(code)
