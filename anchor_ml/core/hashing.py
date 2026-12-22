"""
Canonical hashing -- the single source of truth for every hash the system
produces. Centralising this guarantees that a value hashed during training,
inference, or verification is reproducible byte-for-byte.
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
from pathlib import Path
from typing import Any, Iterable, List, Union

from eth_hash.auto import keccak as _keccak

logger = logging.getLogger(__name__)

_CHUNK = 4096


# ----------------------------------------------------------------------
# Primitive digests
# ----------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    """SHA-256 of a raw byte string, returned as lowercase hex."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """SHA-256 of a string encoded as UTF-8."""
    return sha256_bytes(text.encode("utf-8"))


SALT_BYTES = 32


def new_salt() -> bytes:
    """A fresh random salt for one hashed inference text (32 bytes)."""
    return secrets.token_bytes(SALT_BYTES)


def sha256_salted_text(salt: bytes, text: str) -> str:
    """SHA-256 of ``salt || text`` (UTF-8), as lowercase hex.

    The salt makes a low-entropy text (a class label, a templated query)
    impossible to find by hashing a dictionary of candidates; it is stored
    off-chain and disclosed together with the text when a record is checked.
    """
    if len(salt) != SALT_BYTES:
        raise ValueError(f"A salt is {SALT_BYTES} bytes, got {len(salt)}")
    return sha256_bytes(bytes(salt) + text.encode("utf-8"))


def keccak256(data: bytes) -> bytes:
    """Keccak-256 of raw bytes, as the EVM computes it (not NIST SHA3-256).

    Only for structures the contracts check themselves, namely batch Merkle
    trees (``anchor_ml/anchoring/merkle.py``). Every other hash in the system is SHA-256.
    """
    return _keccak(data)


def sha256_file(path: Union[str, Path], *, chunk: int = _CHUNK) -> str:
    """Streamed SHA-256 of a file's contents.

    The app always reads 4 KiB at a time (the published baseline timings were
    measured so); *chunk* exists only for the hashing measurement, and the
    digest does not depend on it.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------
# Structured digests
# ----------------------------------------------------------------------

def canonical_json(obj: Any) -> str:
    """Serialise *obj* to a canonical JSON string.

    Rules: keys sorted, compact separators, UTF-8 preserved (no \\uXXXX
    escaping). This makes the byte representation deterministic so the
    resulting hash is reproducible across machines and runs.
    """
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sha256_json(obj: Any) -> str:
    """SHA-256 of the canonical JSON representation of *obj*."""
    return sha256_text(canonical_json(obj))


def sha256_json_lines(rows: Iterable[Any]) -> str:
    r"""Streamed SHA-256 over ``canonical_json(row) + "\n"`` for every row.

    Used to fingerprint a dataset split. Canonical JSON escapes newlines
    inside strings, so the line encoding is injective (``["a\nb"]`` and
    ``["a"], ["b"]`` differ), and memory stays flat however many rows.
    """
    h = hashlib.sha256()
    for row in rows:
        h.update(canonical_json(row).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


# Files the Hugging Face Hub adds to a snapshot that are not part of the model
# artifact itself (a model card it auto-generates, git/LFS bookkeeping, caches).
# Excluding them lets a locally-saved model and its Hub snapshot hash identically,
# so artifact verification of a pushed model does not spuriously fail.
_ARTIFACT_IGNORE = frozenset({"README.md", ".gitattributes"})


def _is_ignored_artifact_part(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    # Any hidden directory/file (e.g. .cache, .git, .gitattributes) or known
    # non-artifact files are skipped.
    if any(part.startswith(".") for part in parts):
        return True
    return rel_posix in _ARTIFACT_IGNORE


def artifact_files(directory: Union[str, Path], *, canonical_artifact: bool = True) -> List[Path]:
    """The files :func:`sha256_directory` hashes, in the order it hashes them."""
    root = Path(directory)
    files = []
    for p in sorted(root.rglob("*"), key=lambda x: x.relative_to(root).as_posix()):
        if not p.is_file():
            continue
        if canonical_artifact and _is_ignored_artifact_part(p.relative_to(root).as_posix()):
            continue
        files.append(p)
    return files


def sha256_directory(directory: Union[str, Path], *, canonical_artifact: bool = True,
                     chunk: int = _CHUNK) -> str:
    """Deterministic SHA-256 over every file in a directory tree.

    Files are visited in sorted order of their POSIX relative path. For each
    file both the relative path and the file content are folded into the
    digest, so renaming a file changes the hash.

    When *canonical_artifact* is True (the default) Hub-added bookkeeping files
    (model card, ``.gitattributes``, hidden caches) are ignored so the hash is
    stable whether the model is read from a local folder or a Hub snapshot.
    """
    root = Path(directory)
    h = hashlib.sha256()
    for p in artifact_files(root, canonical_artifact=canonical_artifact):
        h.update(p.relative_to(root).as_posix().encode("utf-8"))
        h.update(b"\0")
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(chunk), b""):
                h.update(block)
    return h.hexdigest()


def sha256_path(path: Union[str, Path], *, chunk: int = _CHUNK) -> str:
    """Hash a model artifact regardless of whether it is a file or a dir."""
    p = Path(path)
    return sha256_directory(p, chunk=chunk) if p.is_dir() else sha256_file(p, chunk=chunk)


# ----------------------------------------------------------------------
# Conversions
# ----------------------------------------------------------------------

def normalize_hash(value: str) -> str:
    """Lower-case a hash and drop any ``0x`` prefix.

    Hashes reach us in both forms -- bare hex from Python, ``0x``-prefixed from
    Solidity and pasted by users -- so every comparison funnels through here.
    """
    digest = str(value or "").strip().lower()
    return digest[2:] if digest.startswith("0x") else digest


def hash_to_bytes32(hash_hex: str) -> bytes:
    """Convert a hex hash string to raw 32 bytes (for Solidity ``bytes32``)."""
    clean = normalize_hash(hash_hex)
    if len(clean) != 64:
        raise ValueError(f"Expected 64 hex chars for bytes32, got {len(clean)}")
    return bytes.fromhex(clean)
