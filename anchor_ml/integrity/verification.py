"""
Verification helpers.

Recompute a model artifact's content hash from wherever it lives -- a local
file/folder or a pinned Hugging Face Hub revision (``repo_id@revision``) -- so
it can be compared against the hash anchored on-chain.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

from anchor_ml.core.config import Config
from anchor_ml.core.hashing import sha256_directory, sha256_path

logger = logging.getLogger(__name__)


def parse_artifact_uri(uri: str) -> Tuple[str, Optional[str]]:
    """Split ``repo_id@revision`` into ``(repo_id, revision)``.

    A local filesystem path is returned unchanged with ``revision=None``.
    """
    if not uri:
        return uri, None
    p = Path(uri)
    if p.exists():
        return uri, None
    if "@" in uri and "://" not in uri:
        repo_id, revision = uri.rsplit("@", 1)
        return repo_id, revision
    return uri, None


def recompute_artifact_hash(artifact_uri: str, token: Optional[str] = None) -> str:
    """Recompute the SHA-256 of an artifact for integrity verification.

    - Local path: hashed directly (file or directory).
    - ``repo_id@revision``: the exact revision is downloaded from the Hub and
      the resulting snapshot directory is hashed.
    """
    repo_or_path, revision = parse_artifact_uri(artifact_uri)

    local = Path(repo_or_path)
    if local.exists():
        return sha256_path(local)

    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        repo_id=repo_or_path,
        revision=revision,
        token=(token or Config.HUGGINGFACE_TOKEN or None),
    )
    return sha256_directory(snapshot)
