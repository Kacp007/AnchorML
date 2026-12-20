"""Verification commands: ``verify`` (one inference record) and
``verify-proof`` (a record of an anchored Merkle batch)."""

from __future__ import annotations

import sys

import click
from web3.exceptions import ContractLogicError

from anchor_ml.anchoring.batches import load_batch, verify_batched_record
from anchor_ml.cli import app
from anchor_ml.cli.app import cli
from anchor_ml.core.config import Config
from anchor_ml.core.hashing import sha256_text


@cli.command()
@click.option("--record-id", required=True, type=int, help="On-chain inference record ID")
@click.option("--input-text", "-i", required=True, help="Original query text")
@click.option("--output-text", "-o", required=True, help="Original answer text")
def verify(record_id, input_text, output_text):
    """Verify that an inference record has not been tampered with."""
    from anchor_ml.inference import InferenceService

    svc = InferenceService(blockchain_service=app.blockchain())
    ok = svc.verify(record_id, input_text, output_text)
    if ok:
        click.echo("VERIFIED -- hashes match the on-chain record.")
    else:
        click.echo("FAILED -- hashes do NOT match. Possible tampering detected.")
    sys.exit(0 if ok else 1)


def _record_hash(text, digest, what: str) -> str:
    if (text is None) == (digest is None):
        raise click.UsageError(f"Give exactly one of --{what}-text and --{what}-hash.")
    return sha256_text(text) if text is not None else digest


@cli.command("verify-proof")
@click.option("--batch-id", required=True, type=int, help="On-chain batch ID")
@click.option("--index", required=True, type=int, help="Record position in the batch (from 0)")
@click.option("--input-text", "-i", default=None, help="Original query text")
@click.option("--output-text", "-o", default=None, help="Original answer text")
@click.option("--input-hash", default=None, help="SHA-256 of the query (hex), instead of --input-text")
@click.option("--output-hash", default=None, help="SHA-256 of the answer (hex), instead of --output-text")
def verify_proof(batch_id, index, input_text, output_text, input_hash, output_hash):
    """Verify a batched record's inclusion proof, in the app and on chain."""
    input_hash = _record_hash(input_text, input_hash, "input")
    output_hash = _record_hash(output_text, output_hash, "output")
    try:
        batch = load_batch(Config.CONTEXT, batch_id)
        result = verify_batched_record(app.blockchain(), batch, index, input_hash, output_hash)
    except (OSError, ValueError, IndexError) as exc:
        raise click.ClickException(Config.redact(exc))
    except ContractLogicError as exc:
        raise click.ClickException(Config.redact(f"Batch {batch_id} cannot be read on chain: {exc}"))

    def verdict(ok: bool) -> str:
        return "VERIFIED" if ok else "FAILED"

    click.echo(f"Batch #{result.batch_id}, record {result.index} of {result.count} "
               f"(model {result.model_id}, file {batch.path.name})")
    click.echo(f"  root (on chain): {result.root}")
    click.echo(f"  leaf:            {result.leaf}")
    click.echo(f"  proof:           {result.proof_length} hashes, {result.proof_bytes} bytes")
    click.echo(f"  in the app:      {verdict(result.in_app)}")
    click.echo(f"  on chain:        {verdict(result.on_chain)}")
    if not result.file_matches_chain:
        click.echo("  warning: the batch file does not match the on-chain batch "
                   "(root, model or count differ); it may be from an earlier deployment.")
    if not result.verified:
        click.echo("FAILED -- the record is not proven part of the batch. "
                   "Possible tampering detected.")
    sys.exit(0 if result.verified else 1)
