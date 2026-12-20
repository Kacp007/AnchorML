"""
Shared helpers for Hugging Face training adapters.

Includes the optional Hub push: if a token is available the model is uploaded
and the exact commit revision is returned so it can be pinned in provenance.
Without a token we simply keep the local artifact (no failure).
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

from anchor_ml.core.config import Config

logger = logging.getLogger(__name__)


def resolve_token(token: Optional[str]) -> str:
    """Pick an explicit token, else fall back to the configured one."""
    return (token or Config.HUGGINGFACE_TOKEN or "").strip()


def push_folder_to_hub(
    local_dir: str,
    repo_id: str,
    token: Optional[str] = None,
    private: bool = True,
) -> Optional[str]:
    """Upload a model folder to the Hub and return ``repo_id@revision``.

    Returns ``None`` (and logs a warning) when no token is configured or the
    upload fails, so the caller can fall back to the local artifact.
    """
    tok = resolve_token(token)
    if not tok:
        logger.warning("No Hugging Face token configured; skipping Hub push.")
        return None

    try:
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        api.upload_folder(repo_id=repo_id, folder_path=str(local_dir))

        revision = None
        try:
            info = api.model_info(repo_id=repo_id)
            revision = getattr(info, "sha", None)
        except Exception:
            logger.debug("Could not read commit sha for %s", repo_id)

        return f"{repo_id}@{revision}" if revision else repo_id
    except Exception as exc:  # network / auth / quota
        logger.warning("Hub push failed for %s: %s", repo_id, exc)
        return None


def maybe_push(
    local_dir: Path,
    push_to_hub: bool,
    repo_id: Optional[str],
    token: Optional[str],
    fallback_uri: str,
) -> str:
    """Return the artifact URI: a pinned Hub ref when pushed, else local."""
    if push_to_hub and repo_id:
        ref = push_folder_to_hub(str(local_dir), repo_id, token=token)
        if ref:
            logger.info("Pushed model to Hub: %s", ref)
            return ref
    return fallback_uri


def discard_trainer_checkpoints(out_dir: Path) -> None:
    """Remove Hugging Face ``checkpoint-*`` trees before hashing the artifact.

    Epoch checkpoints include optimizer state and would otherwise be folded
    into the model hash, which can take tens of minutes and is not the
    registered artifact.
    """
    for path in out_dir.glob("checkpoint-*"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
            logger.info("Removed trainer checkpoint %s", path.name)
