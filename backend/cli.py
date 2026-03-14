"""
CLI
Command-line interface for the AI Audit system.
Run ``python cli.py --help`` for usage.
"""

import json
import logging
import sys
from datetime import datetime

import click

from blockchain_service import BlockchainService
from config import Config
from hash_calculator import HashCalculator
from inference_service import InferenceService
from trainer import Trainer


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _bc() -> BlockchainService:
    return BlockchainService()


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging")
def cli(verbose: bool):
    """AI Audit System -- blockchain-backed AI model auditing."""
    _setup_logging(verbose)


# ------------------------------------------------------------------
# train
# ------------------------------------------------------------------
@cli.command()
@click.option("--backend", type=click.Choice(["sklearn", "huggingface"]), default="sklearn")
@click.option("--dataset", default="imdb", help="Hugging Face dataset name")
@click.option("--max-samples", default=2000, type=int)
@click.option("--model-name", default="text_clf")
@click.option("--model-version", default="1.0.0")
@click.option("--register/--no-register", default=True, help="Register on blockchain after training")
def train(backend, dataset, max_samples, model_name, model_version, register):
    """Train a model and optionally register it on-chain."""
    t = Trainer(models_dir=Config.MODELS_DIR)

    if backend == "sklearn":
        result = t.train_sklearn(
            dataset_name=dataset,
            max_samples=max_samples,
            model_name=model_name,
            model_version=model_version,
        )
    else:
        result = t.train_huggingface(
            dataset_name=dataset,
            max_samples=max_samples,
            model_name=model_name,
            model_version=model_version,
        )

    click.echo(f"Model saved to: {result.model_path}")
    click.echo(f"Model hash:     {result.model_hash}")
    click.echo(f"Dataset hash:   {result.dataset_hash}")
    click.echo(f"Accuracy:       {result.accuracy:.4f}")
    click.echo(f"F1:             {result.f1:.4f}")

    if register:
        bc = _bc()
        res = bc.register_model(
            model_name=result.model_name,
            model_version=result.model_version,
            model_hash=result.model_hash,
            dataset_hash=result.dataset_hash,
            training_params=json.dumps(result.training_params),
            accuracy=int(result.accuracy * 10000),
            model_type=result.model_type,
            description=f"Trained on {dataset} ({max_samples} samples)",
        )
        click.echo(f"Registered on-chain  model_id={res['model_id']}  tx={res['tx_hash']}")


# ------------------------------------------------------------------
# infer
# ------------------------------------------------------------------
@cli.command()
@click.option("--model-id", default="local-hf", help="Model identifier for the blockchain record")
@click.option("--query", "-q", required=True, help="Question / input text")
@click.option("--backend", type=click.Choice(["huggingface", "openai"]), default="huggingface")
@click.option("--store/--no-store", default=True, help="Store record on blockchain")
def infer(model_id, query, backend, store):
    """Run AI inference, hash I/O, and store on blockchain."""
    bc = _bc() if store else None
    svc = InferenceService(blockchain_service=bc)
    result = svc.run(query, model_id=model_id, backend=backend, store_on_chain=store)

    click.echo(f"Question:    {result.question}")
    click.echo(f"Answer:      {result.answer}")
    click.echo(f"Input hash:  {result.input_hash}")
    click.echo(f"Output hash: {result.output_hash}")
    if result.tx_hash:
        click.echo(f"TX hash:     {result.tx_hash}")
        click.echo(f"Record ID:   {result.record_id}")


# ------------------------------------------------------------------
# verify
# ------------------------------------------------------------------
@cli.command()
@click.option("--record-id", required=True, type=int, help="On-chain inference record ID")
@click.option("--input-text", "-i", required=True, help="Original query text")
@click.option("--output-text", "-o", required=True, help="Original answer text")
def verify(record_id, input_text, output_text):
    """Verify that an inference record has not been tampered with."""
    bc = _bc()
    svc = InferenceService(blockchain_service=bc)
    ok = svc.verify(record_id, input_text, output_text)
    if ok:
        click.echo("VERIFIED -- hashes match the on-chain record.")
    else:
        click.echo("FAILED -- hashes do NOT match. Possible tampering detected.")
    sys.exit(0 if ok else 1)


# ------------------------------------------------------------------
# list-models
# ------------------------------------------------------------------
@cli.command("list-models")
@click.option("--owner", default=None, help="Filter by owner address")
def list_models(owner):
    """List models registered on the blockchain."""
    bc = _bc()
    count = bc.get_model_count()
    if count == 0:
        click.echo("No models registered yet.")
        return

    for mid in range(1, count + 1):
        m = bc.get_model(mid)
        if owner and m.owner.lower() != owner.lower():
            continue
        ts = datetime.utcfromtimestamp(m.timestamp).strftime("%Y-%m-%d %H:%M")
        status = "active" if m.is_active else "inactive"
        click.echo(
            f"[{m.model_id}] {m.model_name} v{m.model_version}  "
            f"type={m.model_type}  acc={m.accuracy / 100:.2f}%  "
            f"owner={m.owner[:10]}...  {ts}  [{status}]"
        )


# ------------------------------------------------------------------
# list-records
# ------------------------------------------------------------------
@cli.command("list-records")
@click.option("--user", default=None, help="Filter by user address")
def list_records(user):
    """List inference records stored on the blockchain."""
    bc = _bc()
    count = bc.get_inference_count()
    if count == 0:
        click.echo("No inference records yet.")
        return

    for rid in range(1, count + 1):
        r = bc.get_inference(rid)
        if user and r.user.lower() != user.lower():
            continue
        ts = datetime.utcfromtimestamp(r.timestamp).strftime("%Y-%m-%d %H:%M")
        click.echo(
            f"[{r.record_id}] model={r.model_id}  user={r.user[:10]}...  "
            f"in={r.input_hash[:16]}...  out={r.output_hash[:16]}...  {ts}"
        )


# ------------------------------------------------------------------
# benchmark
# ------------------------------------------------------------------
@cli.command()
@click.option("--iterations", "-n", default=20, type=int, help="Iterations per benchmark")
@click.option("--output", "-o", default=None, help="Write JSON results to file")
def benchmark(iterations, output):
    """Run performance benchmarks."""
    from benchmark import Benchmark

    bc = _bc()
    inf = InferenceService(blockchain_service=bc)
    bench = Benchmark(blockchain_service=bc, inference_service=inf, iterations=iterations)

    click.echo(f"Running benchmarks ({iterations} iterations each)...")
    results = bench.run_all()

    for category, entries in results.items():
        click.echo(f"\n--- {category} ---")
        for entry in entries:
            click.echo(
                f"  {entry['name']:30s}  "
                f"avg={entry['avg_ms']:8.2f}ms  "
                f"p95={entry['p95_ms']:8.2f}ms  "
                f"p99={entry['p99_ms']:8.2f}ms"
            )

    if output:
        with open(output, "w") as f:
            json.dump(results, f, indent=2)
        click.echo(f"\nResults saved to {output}")


if __name__ == "__main__":
    cli()
