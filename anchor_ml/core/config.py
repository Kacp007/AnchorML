"""
``Config``: a thin facade over the active network context.

The context (``core.context.NetworkContext``) is resolved once at import from
the process environment and the root ``.env``. Entry points that take a
``--network`` flag call :func:`activate_network` before building services;
nothing else should switch networks inside a running process.

New code should take a context explicitly. ``Config`` keeps the old
attribute names so existing callers keep working.
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import Iterator, Optional

from anchor_ml.core.context import NetworkContext, resolve_context
from anchor_ml.core.networks import NetworkProfile


class Config:
    CONTEXT: NetworkContext
    PROJECT_ROOT: Path

    # Network selection
    NETWORK: str
    PROFILE: NetworkProfile
    IS_PUBLIC_NETWORK: bool
    CHAIN_ID: int
    RPC_URL: str  # server side only: may embed a provider API key

    # Sign-in with Ethereum
    SIWE_DOMAIN: str
    SIWE_URI: str
    SIWE_SESSION_MINUTES: int

    # Transaction handling
    TX_RECEIPT_TIMEOUT: float
    FINALITY_TIMEOUT: float

    # Deployment
    DEPLOY_BLOCK: int
    DEPLOYMENT_FILE: str

    # AI / ML
    HUGGINGFACE_TOKEN: str
    OPENAI_API_KEY: str
    OPENAI_MODEL: str  # default chat model of the ChatGPT inference backend
    HF_HUB_USER: str  # Hugging Face Hub user for optional model pushes

    # Per-network local state (write locations; see CONTEXT.state for reads)
    MODELS_DIR: str
    MANIFESTS_DIR: str
    BENCHMARK_RESULTS_DIR: str
    TRAINING_PARAMS_DIR: str
    ARTIFACTS_DIR: Path

    @classmethod
    def activate(cls, ctx: NetworkContext) -> NetworkContext:
        """Make *ctx* the process-wide context behind every attribute."""
        s = ctx.setting
        cls.CONTEXT = ctx
        cls.PROJECT_ROOT = ctx.root
        cls.NETWORK = ctx.network
        cls.PROFILE = ctx.profile
        cls.IS_PUBLIC_NETWORK = ctx.profile.is_public
        cls.CHAIN_ID = ctx.profile.chain_id
        cls.RPC_URL = ctx.rpc_url
        cls.SIWE_DOMAIN = s("SIWE_DOMAIN", "localhost:8501")
        cls.SIWE_URI = s("SIWE_URI", "http://localhost:8501")
        cls.SIWE_SESSION_MINUTES = int(s("SIWE_SESSION_MINUTES", "60"))
        cls.TX_RECEIPT_TIMEOUT = ctx.tx.receipt_timeout_s
        cls.FINALITY_TIMEOUT = ctx.tx.finality_timeout_s
        cls.DEPLOY_BLOCK = ctx.deploy_block
        cls.DEPLOYMENT_FILE = ctx.deployment.source if ctx.deployment else ""
        cls.HUGGINGFACE_TOKEN = s("HUGGINGFACE_TOKEN")
        cls.OPENAI_API_KEY = s("OPENAI_API_KEY")
        cls.OPENAI_MODEL = s("OPENAI_MODEL", "gpt-4o-mini")
        cls.HF_HUB_USER = s("HF_HUB_USER")
        cls.MODELS_DIR = str(ctx.state.models.primary)
        cls.MANIFESTS_DIR = str(ctx.state.manifests.primary)
        cls.BENCHMARK_RESULTS_DIR = str(ctx.state.benchmark_results.primary)
        cls.TRAINING_PARAMS_DIR = str(ctx.state.training_params.primary)
        cls.ARTIFACTS_DIR = ctx.artifacts_dir
        return ctx

    @classmethod
    @contextlib.contextmanager
    def using(cls, ctx: NetworkContext) -> Iterator[NetworkContext]:
        """Temporarily activate *ctx* (tests)."""
        previous = cls.CONTEXT
        cls.activate(ctx)
        try:
            yield ctx
        finally:
            cls.activate(previous)

    @classmethod
    def redact(cls, text: object) -> str:
        """Remove RPC URL keys and other secrets from user-visible text."""
        return cls.CONTEXT.redact(text)


def activate_network(network: Optional[str] = None) -> NetworkContext:
    """Resolve the context for *network* (flag > env > .env) and activate it."""
    return Config.activate(resolve_context(network))


class RedactingFormatter(logging.Formatter):
    """Wraps another formatter and redacts secrets from its output."""

    def __init__(self, inner: Optional[logging.Formatter] = None):
        super().__init__()
        self.inner = inner or logging.Formatter()

    def format(self, record: logging.LogRecord) -> str:
        return Config.redact(self.inner.format(record))


def install_log_redaction(logger: Optional[logging.Logger] = None) -> None:
    """Redact secrets from everything the handlers of *logger* (root) emit."""
    target = logger or logging.getLogger()
    for handler in target.handlers:
        if not isinstance(handler.formatter, RedactingFormatter):
            handler.setFormatter(RedactingFormatter(handler.formatter))



def _activate_default() -> None:
    """Best-effort context at import, so library code and tests have one.

    Entry points call :func:`activate_network` themselves, so an unknown
    network in the shell must not break an explicit ``--network`` flag: it
    fails there, loudly, when no flag overrides it.
    """
    try:
        Config.activate(resolve_context())
    except ValueError as exc:
        logging.getLogger(__name__).debug("default network unusable (%s); using localhost", exc)
        Config.activate(resolve_context("localhost"))


_activate_default()
