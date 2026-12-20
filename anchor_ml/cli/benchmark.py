"""``benchmark``: the synthetic benchmark (hashing, chain calls, inference)."""

from __future__ import annotations

from datetime import datetime, timezone

import click

from anchor_ml.cli import app
from anchor_ml.cli.app import cli


def _print_summary(results) -> None:
    for category, entries in results.items():
        click.echo(f"\n--- {category} ---")
        if category == "hardware":
            hw = entries[0]
            click.echo(
                f"  cpu={hw.get('cpu', '?')}  cores={hw.get('cpu_cores')}  "
                f"ram={hw.get('ram_gb')}GB  gpu={hw.get('gpu') or 'none'}"
            )
            continue
        for entry in entries:
            line = (
                f"  {entry['name']:24s}  "
                f"avg={entry.get('avg_ms', 0):8.2f}ms  "
                f"p95={entry.get('p95_ms', 0):8.2f}ms  "
                f"p99={entry.get('p99_ms', 0):8.2f}ms"
            )
            if "avg_gas" in entry:
                line += f"  gas={entry['avg_gas']:>10.0f}  cost={entry['avg_cost_gwei']:.4f}gwei"
            click.echo(line)


@cli.command()
@click.option("--iterations", "-n", default=20, show_default=True, type=click.IntRange(min=1),
              help="Iterations per benchmark")
@click.pass_obj
def benchmark(obj, iterations):
    """Run the synthetic benchmark on the selected network.

    SHA-256 of 1 KB-10 MB in memory, registerModel, storeRecord, getRecord,
    inference and inference + storeRecord, each timed around the whole call.
    Not comparable with `anchor-ml measure` scenarios. Sends 3 x ITERATIONS
    transactions. Results go to benchmark-results/<network>/.
    """
    from anchor_ml.inference.service import InferenceService
    from anchor_ml.measurement import benchmark as synthetic
    from anchor_ml.measurement.environment import describe_network

    ctx = obj["context"]
    bc = app.blockchain()
    inf = InferenceService(blockchain_service=bc)
    bench = synthetic.Benchmark(blockchain_service=bc, inference_service=inf, iterations=iterations)
    network = describe_network(bc.w3, ctx.profile, account=bc.address, rpc_url=ctx.rpc_url)
    run_id = synthetic.new_run_id()
    started_at = datetime.now(timezone.utc).isoformat()

    click.echo(f"Running benchmarks ({iterations} iterations each)...")
    hardware, results = bench.run_results()
    _print_summary(synthetic.summary_dict(hardware, results))

    paths = synthetic.write_results(ctx, run_id, started_at, hardware, network, results)
    click.echo("")
    for path in paths.values():
        click.echo(f"Wrote {path}")
