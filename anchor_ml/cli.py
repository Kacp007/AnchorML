"""
CLI
Command-line interface of anchor-ml.
Run ``anchor-ml --help`` (or ``python -m anchor_ml --help``) for usage.
"""

import json
import logging
import sys

import click
from web3.exceptions import ContractLogicError

from anchor_ml.anchoring.batches import load_batch, verify_batched_record
from anchor_ml.chain import BlockchainService
from anchor_ml.core.config import Config, activate_network, install_log_redaction
from anchor_ml.core.formatting import format_accuracy, format_timestamp
from anchor_ml.core.hashing import sha256_text
from anchor_ml.core.networks import PROFILES
from anchor_ml.inference import InferenceService
from anchor_ml.training import TrainingService, list_trainers, get_trainer_class


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    install_log_redaction()


def _bc() -> BlockchainService:
    return BlockchainService()


def _parse_params(raw: tuple) -> dict:
    """Turn ``("C=0.5", "max_features=3000")`` into ``{"C": 0.5, "max_features": 3000}``."""
    parsed = {}
    for item in raw:
        if "=" not in item:
            raise click.BadParameter(f"Expected KEY=VALUE, got: {item}")
        key, val = item.split("=", 1)
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        parsed[key.strip()] = val
    return parsed


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging")
@click.option(
    "--network",
    type=click.Choice(list(PROFILES)),
    default=None,
    help="Chain to use (default: ANCHOR_ML_NETWORK from the environment or .env, else localhost)",
)
def cli(verbose: bool, network: str):
    """anchor-ml: blockchain-anchored audit trail for ML models."""
    _setup_logging(verbose)
    ctx = activate_network(network)
    # stderr, so scripts parsing stdout are unaffected.
    click.echo(ctx.describe(), err=True)


# ------------------------------------------------------------------
# train
# ------------------------------------------------------------------
@cli.command()
@click.option("--backend", default="sklearn/LogisticRegression",
              help="Trainer key (run `list-trainers` to see all)")
@click.option("--dataset", default="imdb", help="Hugging Face dataset name")
@click.option("--max-samples", default=2000, type=int)
@click.option("--model-name", default="text_clf")
@click.option("--model-version", default="1.0.0")
@click.option("--register/--no-register", default=True, help="Register on blockchain after training")
@click.option("--push-hub/--no-push-hub", default=False, help="Push the model to the Hugging Face Hub")
@click.option("--hub-repo", default=None, help="Target Hub repo id (e.g. user/model)")
@click.option("--param", "-p", multiple=True, help="Extra hyper-param KEY=VALUE (repeatable)")
def train(backend, dataset, max_samples, model_name, model_version, register, push_hub, hub_repo, param):
    """Train a model, build provenance, and optionally register it on-chain."""
    extra = _parse_params(param)
    if push_hub:
        extra.update({"push_to_hub": True, "hub_repo_id": hub_repo})

    svc = TrainingService(blockchain_service=_bc() if register else None)
    outcome = svc.train_and_register(
        backend=backend,
        register=register,
        description=f"Trained on {dataset} ({max_samples} samples)",
        dataset_name=dataset,
        max_samples=max_samples,
        model_name=model_name,
        model_version=model_version,
        **extra,
    )

    result = outcome.training
    click.echo(f"Model saved to: {result.model_path}")
    click.echo(f"Artifact URI:   {result.artifact_uri}")
    click.echo(f"Model hash:     {result.model_hash}")
    click.echo(f"Dataset hash:   {result.dataset_hash}")
    click.echo(f"Task / fw:      {result.task_type} / {result.framework}")
    click.echo(f"Accuracy:       {result.accuracy:.4f}")
    click.echo(f"F1:             {result.f1:.4f}")

    reg = outcome.registration
    if reg:
        click.echo(f"Provenance hash: {reg.provenance_hash}")
        click.echo(f"Manifest:        {reg.manifest_path}")
        if reg.model_id is not None:
            gas = reg.gas.get("gas_used") if reg.gas else "n/a"
            click.echo(f"Registered on-chain  model_id={reg.model_id}  tx={reg.tx_hash}  gas={gas}")


# ------------------------------------------------------------------
# list-trainers
# ------------------------------------------------------------------
@cli.command("list-trainers")
def cmd_list_trainers():
    """Show all available training backends."""
    keys = list_trainers()
    click.echo(f"{len(keys)} training backends available:\n")
    for key in keys:
        cls = get_trainer_class(key)
        defaults = cls.default_params()
        click.echo(f"  {key}")
        for k, v in defaults.items():
            click.echo(f"    {k} = {v}")
        click.echo()


# ------------------------------------------------------------------
# infer
# ------------------------------------------------------------------
@cli.command()
@click.option("--model-id", type=int, default=1, help="Numeric on-chain model ID (uint256)")
@click.option("--query", "-q", required=True, help="Question / input text")
@click.option("--backend", type=click.Choice(["huggingface", "local", "openai"]), default="huggingface")
@click.option("--hf-model", default="google/flan-t5-small", help="HF Hub model id (huggingface backend)")
@click.option("--local-model", default="", help="Trained model name/path under models/ (local backend)")
@click.option("--openai-model", default=None, help="OpenAI chat model (openai backend; overrides OPENAI_MODEL)")
@click.option("--store/--no-store", default=True, help="Store record on blockchain")
def infer(model_id, query, backend, hf_model, local_model, openai_model, store):
    """Run AI inference, hash I/O, and store on blockchain."""
    bc = _bc() if store else None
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
# verify-proof
# ------------------------------------------------------------------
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
        result = verify_batched_record(_bc(), batch, index, input_hash, output_hash)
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
        status = "active" if m.is_active else "inactive"
        click.echo(
            f"[{m.model_id}] {m.model_name} v{m.model_version}  "
            f"type={m.model_type}  acc={format_accuracy(m.accuracy)}  "
            f"owner={m.owner[:10]}...  {format_timestamp(m.timestamp)}  [{status}]"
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
        click.echo(
            f"[{r.record_id}] model={r.model_id}  user={r.user[:10]}...  "
            f"in={r.input_hash[:16]}...  out={r.output_hash[:16]}...  {format_timestamp(r.timestamp)}"
        )


# ------------------------------------------------------------------
# benchmark
# ------------------------------------------------------------------
@cli.command()
@click.option("--iterations", "-n", default=20, type=int, help="Iterations per benchmark")
@click.option("--output", "-o", default=None, help="Write JSON results to file")
def benchmark(iterations, output):
    """Run performance benchmarks."""
    from anchor_ml.benchmark import Benchmark

    bc = _bc()
    inf = InferenceService(blockchain_service=bc)
    bench = Benchmark(blockchain_service=bc, inference_service=inf, iterations=iterations)

    click.echo(f"Running benchmarks ({iterations} iterations each)...")
    results = bench.run_all()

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

    if output:
        with open(output, "w") as f:
            json.dump(results, f, indent=2)
        click.echo(f"\nResults saved to {output}")


def main() -> None:
    """Entry point of the ``anchor-ml`` command and ``python -m anchor_ml``."""
    cli(prog_name="anchor-ml")


if __name__ == "__main__":
    main()
