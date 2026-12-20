"""The ``anchor-ml`` command group and what every command shares.

The group resolves the network once (``--network``, else ``ANCHOR_ML_NETWORK``
from the environment, else ``.env``, else ``localhost``), prints it to stderr
and installs log redaction. Commands reach the chain through
:func:`blockchain`, so tests can replace it in one place.
"""

from __future__ import annotations

import logging
import sys

import click

from anchor_ml.chain import BlockchainService
from anchor_ml.core.config import activate_network, install_log_redaction
from anchor_ml.core.networks import PROFILES


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    install_log_redaction()


def blockchain() -> BlockchainService:
    """The blockchain service of the active network (operator key)."""
    return BlockchainService()


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging")
@click.option(
    "--network",
    type=click.Choice(list(PROFILES)),
    default=None,
    help="Chain to use (default: ANCHOR_ML_NETWORK from the environment or .env, else localhost)",
)
@click.pass_context
def cli(click_ctx: click.Context, verbose: bool, network: str):
    """anchor-ml: blockchain-anchored audit trail for ML models."""
    _setup_logging(verbose)
    ctx = activate_network(network)
    click_ctx.obj = {"context": ctx, "verbose": verbose}
    # stderr, so callers parsing stdout are unaffected.
    click.echo(ctx.describe(), err=True)


def main() -> None:
    """Entry point of the ``anchor-ml`` command and ``python -m anchor_ml``."""
    # Windows consoles (cp1252) cannot print every character ("±"); never
    # crash on output.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    cli(prog_name="anchor-ml")
