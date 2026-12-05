#!/usr/bin/env python3
"""Measure registerModel / storeRecord on one network and write CSV.

Each operation is sent ``-n`` times (default 50) after a warm-up, one
transaction at a time. Gas, cost, time to inclusion, time to ``safe`` and to
``finalized`` are recorded per transaction; the summary has mean ± SD, median
and P95 next to a description of the network (client version, peers, block
time, nodes).

The network is resolved like everywhere else: ``--network``, else
``AI_AUDIT_NETWORK`` from the environment, else ``.env``, else ``localhost``.
Public networks need a funded ``TESTNET_PRIVATE_KEY``, an RPC URL and a
deployment (see docs/TESTNET.md)::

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
    p.add_argument("--no-finality", action="store_true",
                   help="skip safe/finalized tracking (inclusion only)")
    p.add_argument("--finality-timeout", type=float, default=None,
                   help="seconds to wait for the last tx to finalize "
                        "(default FINALITY_TIMEOUT, 1800)")
    p.add_argument("--inclusion-timeout", type=float, default=None,
                   help="seconds to wait for each tx's inclusion "
                        "(default TX_RECEIPT_TIMEOUT)")
    p.add_argument("--model-id", type=int, default=None,
                   help="existing model id for storeRecord (default: register one)")
    p.add_argument("--network-nodes", default=None,
                   help="node count of the whole network (not available via RPC)")
    p.add_argument("--network-nodes-source", default=None,
                   help="where --network-nodes comes from (crawler, docs, date)")
    p.add_argument("--block-sample", type=int, default=100,
                   help="recent blocks the average block time is taken over")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="output directory (default benchmark-results/<network>)")
    p.add_argument("--dry-run", action="store_true",
                   help="preflight, network description and cost estimate only")
    p.add_argument("-y", "--yes", action="store_true",
                   help="do not ask for confirmation before spending testnet ETH")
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
    from tx_matrix import OPS, MatrixConfig, Operation, TxMatrix, describe_network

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

    cfg = MatrixConfig(
        iterations=args.iterations,
        ops=[op for op in OPS if op.value in wanted],
        warmup=max(0, args.warmup),
        track_finality=not args.no_finality,
        finality_timeout_s=args.finality_timeout or ctx.tx.finality_timeout_s,
        inclusion_timeout_s=args.inclusion_timeout or ctx.tx.receipt_timeout_s,
        model_id=args.model_id,
        network_nodes=args.network_nodes,
        network_nodes_source=args.network_nodes_source,
        block_sample=args.block_sample,
    )
    results = ctx.results.in_dir(args.out_dir) if args.out_dir else ctx.results
    matrix = TxMatrix(bc, cfg, results=results)

    try:
        pre = matrix.preflight()
    except Exception as exc:
        print(f"Preflight failed: {ctx.redact(exc)}")
        return 1
    print(f"Account: {pre['account']}  balance {pre['balance_eth']:.6f} ETH")
    print(f"Gas estimate per tx: {pre['gas_estimate_per_op']}")
    print(
        f"Transactions: {pre['tx_count']} (+1 setup registerModel when needed); "
        f"expected cost ~{pre['expected_cost_eth']:.6f} ETH, "
        f"upper bound {pre['max_cost_eth']:.6f} ETH"
    )
    if not pre["sufficient_balance"]:
        print("WARNING: balance is below the upper-bound cost estimate.")

    if args.dry_run:
        info = describe_network(
            bc.w3, profile, account=bc.address, rpc_url=ctx.rpc_url,
            network_nodes=args.network_nodes,
            network_nodes_source=args.network_nodes_source,
            block_sample=args.block_sample,
        )
        print("\nNetwork description:")
        for key, value in info.items():
            print(f"  {key:22} {value}")
        print(f"\nResults would go to {results.directory}")
        return 0

    if profile.is_public and not args.network_nodes:
        print(
            "Note: --network-nodes not given; the CSV will say 'n/a'. The "
            "network's node count is not available over JSON-RPC."
        )
    if profile.is_public and not args.yes:
        answer = input("Send the transactions now? [y/N] ").strip().lower()
        if answer not in ("y", "yes", "t", "tak"):
            print("Cancelled.")
            return 0

    result = matrix.run()
    print()
    if result.aborted:
        print(f"Run aborted: {result.aborted}")
    if result.finality_timeout:
        print(f"Incomplete: {result.finality_timeout}")
    for row in result.summary:
        if row["metric"] in ("gas_used", "inclusion_ms", "finality_ms"):
            print(
                f"  {row['op']:14} {row['metric']:13} n={row['n']:<3} "
                f"{row['mean_pm_sd']:>28}  median {row['median']}  p95 {row['p95']}"
            )
    print(f"\nRaw:     {result.raw_path}")
    print(f"Summary: {result.summary_path}")
    if result.matrix_path:
        print(f"Matrix:  {result.matrix_path}")
    elif result.incomplete:
        print("Matrix:  not updated (incomplete runs are never appended)")
    return 1 if result.incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
