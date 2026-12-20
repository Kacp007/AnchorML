"""``training-matrix``: train and register the fixed matrix of models."""

from __future__ import annotations

import click

from anchor_ml.cli.app import cli


@cli.command("training-matrix")
@click.option("--only", multiple=True, metavar="ID", help="Run this row id only (repeatable, e.g. S1).")
@click.option("--sklearn-only", is_flag=True, help="Skip Hugging Face rows (S1-S6 and S2b only).")
@click.option("--no-register", is_flag=True, help="Train only; do not send registerModel transactions.")
@click.option("--force", is_flag=True, help="Train even if that name/version is already registered.")
@click.option("--fail-fast", is_flag=True, help="Stop on the first failed training.")
@click.option("--dry-run", is_flag=True, help="Print the training commands and exit.")
@click.pass_obj
def training_matrix(obj, only, sklearn_only, no_register, force, fail_fast, dry_run):
    """Train and register the evaluation matrix, one model at a time.

    Each row runs `anchor-ml train` in its own process, so rows never share
    memory or warm caches. Results go to benchmark-results/<network>/.
    """
    from anchor_ml.training import matrix

    try:
        code = matrix.run(obj["context"], only=only, sklearn_only=sklearn_only,
                          register=not no_register, force=force, fail_fast=fail_fast,
                          dry_run=dry_run)
    except SystemExit as exc:
        if isinstance(exc.code, str):
            raise click.ClickException(exc.code)
        raise
    raise SystemExit(code)
