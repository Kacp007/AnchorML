"""Inference commands: ``infer``, ``list-records``."""

from __future__ import annotations

import click

from anchor_ml.cli import app
from anchor_ml.cli.app import cli
from anchor_ml.core.formatting import format_timestamp


@cli.command()
@click.option("--model-id", type=int, default=1, help="Numeric on-chain model ID (uint256)")
@click.option("--query", "-q", required=True, help="Question / input text")
@click.option("--backend", type=click.Choice(["huggingface", "local", "openai"]), default="huggingface")
@click.option("--hf-model", default="google/flan-t5-small", help="HF Hub model id (huggingface backend)")
@click.option("--local-model", default="", help="Trained model in models/<network>/, or a path (local backend)")
@click.option("--openai-model", default=None, help="OpenAI chat model (openai backend; overrides OPENAI_MODEL)")
@click.option("--store/--no-store", default=True, help="Store record on blockchain")
def infer(model_id, query, backend, hf_model, local_model, openai_model, store):
    """Run AI inference, hash I/O with fresh salts, and store on blockchain."""
    from anchor_ml.inference import InferenceService

    bc = app.blockchain() if store else None
    svc = InferenceService(blockchain_service=bc)
    result = svc.run(
        query,
        model_id=model_id,
        backend=backend,
        store_on_chain=store,
        hf_model_id=hf_model,
        local_model_path=local_model,
        openai_model=openai_model,
    )

    click.echo(f"Question:    {result.question}")
    click.echo(f"Answer:      {result.answer}")
    click.echo(f"Input hash:  {result.input_hash}")
    click.echo(f"Output hash: {result.output_hash}")
    click.echo(f"Input salt:  {result.input_salt}")
    click.echo(f"Output salt: {result.output_salt}")
    if result.tx_hash:
        click.echo(f"TX hash:     {result.tx_hash}")
        click.echo(f"Record ID:   {result.record_id}")


@cli.command("list-records")
@click.option("--user", default=None, help="Filter by user address")
def list_records(user):
    """List inference records stored on the blockchain."""
    bc = app.blockchain()
    count = bc.get_inference_count()
    if count == 0:
        click.echo("No inference records yet.")
        return

    for rid in range(1, count + 1):
        r = bc.get_inference(rid)
        if user and r.user.lower() != user.lower():
            continue
        click.echo(
            f"[{r.record_id}] model={r.model_id}  user={r.user[:10]}...  "
            f"in={r.input_hash[:16]}...  out={r.output_hash[:16]}...  {format_timestamp(r.timestamp)}"
        )
