#!/usr/bin/env python3
"""Run one measurement scenario on one network and write CSV.

Every scenario runs on the shared harness (``anchor_ml/measurement``): its cells
are visited once per repetition in a seeded random order, and the summary
holds mean ± SD, median and P95 per (cell, metric) next to a description of
the network. ``--seed`` reproduces a run's order; the seed is in every row.

The network is resolved like everywhere else: ``--network``, else
``ANCHOR_ML_NETWORK``, else ``.env``, else ``localhost``. Measure locally on
the clean ``bench`` node, never on the app's persistent ``localhost``::

    docker compose up -d anvil-bench
    npx hardhat run scripts/deploy.js --network bench
    python scripts/run_scenarios.py --scenario tx_matrix --network bench --reps 3 --yes

Dry run (preflight, network description, cost estimate; sends nothing)::

    python scripts/run_scenarios.py --scenario tx_matrix --network baseSepolia --dry-run

Output (``benchmark-results/<network>/``, UTF-8 with BOM):

* ``<network>_<scenario>_<run>_raw.csv``          one row per unit (e.g. transaction)
* ``<network>_<scenario>_<run>_repetitions.csv``  one row per (cell, repetition),
  when the scenario has repetition-level metrics
* ``<network>_<scenario>_<run>_summary.csv``      one row per (cell, metric)
* ``<network>_<scenario>.csv``                    summaries of every complete run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _int_list(text: str):
    try:
        values = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a comma list of integers, got {text!r}")
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError("sizes must be positive integers")
    return values


def parse_args(argv=None) -> argparse.Namespace:
    from anchor_ml.core.networks import PROFILES
    from anchor_ml.measurement.console import add_run_arguments
    from anchor_ml.measurement.registry import load

    scenarios = load()
    p = argparse.ArgumentParser(
        description="Run a measurement scenario -> CSV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Scenarios:\n" + "\n".join(
            f"  {key:12} {entry.description}" for key, entry in sorted(scenarios.items())),
    )
    p.add_argument("--scenario", required=True, choices=sorted(scenarios))
    p.add_argument("--network", choices=list(PROFILES), default=None,
                   help="chain to measure (default: ANCHOR_ML_NETWORK, else localhost)")
    p.add_argument("--reps", type=int, default=None,
                   help="repetitions of every cell (default: the scenario's)")
    p.add_argument("--k", type=_int_list, default=None,
                   help="comma list of sizes, e.g. 1,10,100,1000 (default: the scenario's)")
    p.add_argument("--artifact", type=Path, action="append", default=[],
                   help="model artifact path, relative to the repo root (repeatable; "
                        "overhead runs once per artifact)")
    p.add_argument("--model-id", type=int, default=None,
                   help="existing model id to refer to (default: register one)")
    add_run_arguments(p)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    # Windows consoles (cp1252) cannot print "±"; never crash on output.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    from anchor_ml.chain import BlockchainService
    from anchor_ml.core.config import activate_network, install_log_redaction
    from anchor_ml.core.context import DeploymentError
    from anchor_ml.measurement.preflight import check_inference_store
    from anchor_ml.measurement.console import execute, runner_options
    from anchor_ml.measurement.registry import SCENARIOS, ScenarioOptions
    from anchor_ml.measurement.runner import Runner

    install_log_redaction()
    ctx = activate_network(args.network)
    print(ctx.describe())
    if args.reps is not None and args.reps < 1:
        print("--reps must be >= 1")
        return 2

    try:
        bc = BlockchainService(context=ctx)
    except (ValueError, DeploymentError) as exc:
        print(f"Cannot use {ctx.profile.key}: {ctx.redact(exc)}")
        return 2
    try:
        check_inference_store(bc)
    except Exception as exc:
        print(ctx.redact(exc))
        return 2

    options = ScenarioOptions(ks=args.k, artifacts=list(args.artifact), model_id=args.model_id)
    try:
        built = SCENARIOS[args.scenario].build(bc, options)
    except (ValueError, OSError) as exc:
        print(f"Cannot set up {args.scenario}: {ctx.redact(exc)}")
        return 2
    # Some scenarios run once per artifact: one run (and file set) each.
    scenarios = built if isinstance(built, list) else [built]
    code = 0
    for i, scenario in enumerate(scenarios):
        if len(scenarios) > 1:
            print()
            print(f"=== Run {i + 1}/{len(scenarios)}: {scenario.subject} ===")
        runner = Runner(bc, scenario, repetitions=args.reps, **runner_options(args, ctx))
        code = execute(runner, dry_run=args.dry_run, assume_yes=args.yes) or code
    return code


if __name__ == "__main__":
    sys.exit(main())
