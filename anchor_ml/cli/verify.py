"""Verification commands: ``verify`` (one inference record) and
``verify-proof`` (a record of an anchored Merkle batch).

Records commit to salted hashes. The salts are read from the network's salt
store by the record's input hash, or given with ``--input-salt`` and
``--output-salt`` when the record's owner disclosed them.
"""

from __future__ import annotations

import sys
from typing import Optional

import click
from web3.exceptions import ContractLogicError

from anchor_ml.anchoring.batches import load_batch, verify_batched_record
from anchor_ml.cli import app
from anchor_ml.cli.app import cli
from anchor_ml.core.config import Config
from anchor_ml.integrity.record_salts import RecordSalts, SaltNotFound, load_salts


def _salt_options(command):
    command = click.option("--output-salt", default=None,
                           help="Salt of the answer hash (hex), if disclosed to you")(command)
    return click.option("--input-salt", default=None,
                        help="Salt of the query hash (hex), if disclosed to you")(command)


def _given_salts(input_salt: Optional[str], output_salt: Optional[str]) -> Optional[RecordSalts]:
    if input_salt is None and output_salt is None:
        return None
    if input_salt is None or output_salt is None:
        raise click.UsageError("Give both --input-salt and --output-salt, or neither.")
    try:
        return RecordSalts.from_hex(input_salt, output_salt)
    except ValueError as exc:
        raise click.UsageError(str(exc))


@cli.command()
@click.option("--record-id", required=True, type=int, help="On-chain inference record ID")
@click.option("--input-text", "-i", required=True, help="Original query text")
@click.option("--output-text", "-o", required=True, help="Original answer text")
@_salt_options
def verify(record_id, input_text, output_text, input_salt, output_salt):
    """Verify that an inference record has not been tampered with."""
    from anchor_ml.inference import InferenceService

    salts = _given_salts(input_salt, output_salt)
    svc = InferenceService(blockchain_service=app.blockchain())
    try:
        ok = svc.verify(record_id, input_text, output_text, salts)
    except SaltNotFound as exc:
        raise click.ClickException(str(exc))
    if ok:
        click.echo("VERIFIED -- hashes match the on-chain record.")
    else:
        click.echo("FAILED -- hashes do NOT match. Possible tampering detected.")
    sys.exit(0 if ok else 1)


def _record_hashes(batch, index: int, texts, digests, salts: Optional[RecordSalts]):
    """The record's (input, output) hashes from its texts or as given."""
    for what, text, digest in zip(("input", "output"), texts, digests):
        if (text is None) == (digest is None):
            raise click.UsageError(f"Give exactly one of --{what}-text and --{what}-hash.")
    if texts[0] is None and texts[1] is None:
        if salts is not None:
            raise click.UsageError("Salts go with --input-text/--output-text, not with hashes.")
        return digests
    if texts[0] is None or texts[1] is None:
        raise click.UsageError("Give both texts or both hashes: a salted hash needs its text.")
    if salts is None:
        # The leaf's stored input hash names the salt file; the hashes are
        # then recomputed from the texts and checked against the chain.
        stored = next((r for r in batch.records if r.index == index), None)
        if stored is None:
            raise IndexError(f"Batch {batch.batch_id} has no record {index}")
        salts = load_salts(Config.CONTEXT.state.record_salts, stored.input_hash)
    return salts.hashes(texts[0], texts[1])


@cli.command("verify-proof")
@click.option("--batch-id", required=True, type=int, help="On-chain batch ID")
@click.option("--index", required=True, type=int, help="Record position in the batch (from 0)")
@click.option("--input-text", "-i", default=None, help="Original query text")
@click.option("--output-text", "-o", default=None, help="Original answer text")
@click.option("--input-hash", default=None, help="Salted SHA-256 of the query (hex), instead of --input-text")
@click.option("--output-hash", default=None, help="Salted SHA-256 of the answer (hex), instead of --output-text")
@_salt_options
def verify_proof(batch_id, index, input_text, output_text, input_hash, output_hash,
                 input_salt, output_salt):
    """Verify a batched record's inclusion proof, in the app and on chain."""
    salts = _given_salts(input_salt, output_salt)
    try:
        batch = load_batch(Config.CONTEXT, batch_id)
        input_hash, output_hash = _record_hashes(
            batch, index, (input_text, output_text), (input_hash, output_hash), salts)
        result = verify_batched_record(app.blockchain(), batch, index, input_hash, output_hash)
    except SaltNotFound as exc:
        raise click.ClickException(str(exc))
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
