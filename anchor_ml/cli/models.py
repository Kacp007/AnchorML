"""Model commands: ``train``, ``list-trainers``, ``list-models``."""

from __future__ import annotations

import json

import click

from anchor_ml.cli import app
from anchor_ml.cli.app import cli
from anchor_ml.core.formatting import format_accuracy, format_timestamp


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
    from anchor_ml.training import TrainingService

    extra = _parse_params(param)
    if push_hub:
        extra.update({"push_to_hub": True, "hub_repo_id": hub_repo})

    svc = TrainingService(blockchain_service=app.blockchain() if register else None)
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


@cli.command("list-trainers")
def list_trainers_command():
    """Show all available training backends."""
    from anchor_ml.training import get_trainer_class, list_trainers

    keys = list_trainers()
    click.echo(f"{len(keys)} training backends available:\n")
    for key in keys:
        cls = get_trainer_class(key)
        defaults = cls.default_params()
        click.echo(f"  {key}")
        for k, v in defaults.items():
            click.echo(f"    {k} = {v}")
        click.echo()


@cli.command("list-models")
@click.option("--owner", default=None, help="Filter by owner address")
def list_models(owner):
    """List models registered on the blockchain."""
    bc = app.blockchain()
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
