#!/usr/bin/env python3
"""Measure registerModel / storeRecord on one network and write CSV.

Scenario XII on the shared harness (``backend/scenarios``). Each operation is
sent ``-n`` times (default 50) after a warm-up, one transaction at a time;
each repetition sends both operations in a seeded random order (``--seed``).
Gas, cost, time to inclusion, time to ``safe`` and to ``finalized`` are
recorded per transaction; the summary has mean ± SD, median and P95 next to a
description of the network (client version, peers, block time, nodes).

The network is resolved like everywhere else: ``--network``, else
``AI_AUDIT_NETWORK`` from the environment, else ``.env``, else ``localhost``.
Public networks need a funded ``TESTNET_PRIVATE_KEY``, an RPC URL and a
deployment (see README.md)::

    npm run deploy:sepolia

Dry run (network description + cost estimate, sends nothing)::

    python scripts/run_tx_matrix.py --network sepolia --dry-run

Full run (Sepolia L1; Base Sepolia L2 for comparison)::

    python scripts/run_tx_matrix.py --network sepolia \\
        --network-nodes <N> --network-nodes-source "<crawler/explorer, date>"
    python scripts/run_tx_matrix.py --network baseSepolia \\
        --network-nodes 1 --network-nodes-source "single sequencer"

Local run against Anvil (finality = inclusion there)::

    python scripts/run_tx_matrix.py --network localhost -n 3 --yes

Output (``benchmark-results/<network>/``, UTF-8 with BOM):

* ``<network>_tx_matrix_<run>_raw.csv``      one row per transaction
* ``<network>_tx_matrix_<run>_summary.csv``  one row per (operation, metric)
* ``<network>_tx_matrix.csv``                summaries of every complete run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


def parse_args(argv=None) -> argparse.Namespace:
    from core.networks import PROFILES
    from scenarios.console import add_run_arguments

    p = argparse.ArgumentParser(
        description="registerModel/storeRecord transaction matrix -> CSV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--network", choices=list(PROFILES), default=None,
                   help="chain to measure (default: AI_AUDIT_NETWORK, else localhost)")
    p.add_argument("-n", "--iterations", type=int, default=50,
                   help="measured transactions per operation (default 50)")
    p.add_argument("--ops", default="register,store",
                   help="comma list of register,store (default both)")
    p.add_argument("--warmup", type=int, default=1,
                   help="unmeasured transactions per operation first (default 1)")
    p.add_argument("--model-id", type=int, default=None,
                   help="existing model id for storeRecord (default: register one)")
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

    from core.blockchain import BlockchainService
    from core.config import activate_network, install_log_redaction
    from core.context import DeploymentError
    from scenarios.console import execute, runner_options
    from scenarios.runner import Runner
    from scenarios.tx_matrix import OPS, TxMatrixScenario

    install_log_redaction()
    ctx = activate_network(args.network)
    print(ctx.describe())

    wanted = [o.strip() for o in args.ops.split(",") if o.strip()]
    known = {op.value for op in OPS}
    unknown = [o for o in wanted if o not in known]
    if unknown or not wanted:
        print(f"Unknown --ops {unknown}; choose from {', '.join(sorted(known))}")
        return 2
    if args.iterations < 1:
        print("-n must be >= 1")
        return 2

    profile = ctx.profile
    try:
        bc = BlockchainService(context=ctx)
    except (ValueError, DeploymentError) as exc:
        print(f"Cannot use {profile.key}: {ctx.redact(exc)}")
        return 2

    scenario = TxMatrixScenario(bc, ops=[op for op in OPS if op.value in wanted],
                                model_id=args.model_id, warmup=args.warmup)
    runner = Runner(bc, scenario, repetitions=args.iterations, **runner_options(args, ctx))
    return execute(runner, dry_run=args.dry_run, assume_yes=args.yes)


if __name__ == "__main__":
    sys.exit(main())
