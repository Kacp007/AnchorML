"""
Canonical hashing -- the single source of truth for every hash the system
produces. Centralising this guarantees that a value hashed during training,
inference, or verification is reproducible byte-for-byte.

See ``docs/HASHING_SPEC.md`` for the formal rules.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Union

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


def sha256_file(path: Union[str, Path]) -> str:
    """Streamed SHA-256 of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def md5_file(path: Union[str, Path]) -> str:
    """Streamed MD5 of a file's contents (kept for backward compatibility)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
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


def sha256_texts(texts: Iterable[str]) -> str:
    """SHA-256 of newline-joined texts (used to fingerprint a dataset)."""
    return sha256_text("\n".join(texts))


def sha256_directory(directory: Union[str, Path]) -> str:
    """Deterministic SHA-256 over every file in a directory tree.

    Files are visited in sorted order of their POSIX relative path. For each
    file both the relative path and the file content are folded into the
    digest, so renaming a file changes the hash.
    """
    root = Path(directory)
    h = hashlib.sha256()
    for p in sorted(root.rglob("*"), key=lambda x: x.relative_to(root).as_posix()):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(_CHUNK), b""):
                h.update(block)
    return h.hexdigest()


def sha256_path(path: Union[str, Path]) -> str:
    """Hash a model artifact regardless of whether it is a file or a dir."""
    p = Path(path)
    return sha256_directory(p) if p.is_dir() else sha256_file(p)


# ----------------------------------------------------------------------
# Verification + conversions
# ----------------------------------------------------------------------

def verify_file_hash(
    path: Union[str, Path], expected_hash: str, algorithm: str = "sha256"
) -> bool:
    if algorithm.lower() == "sha256":
        actual = sha256_file(path)
    elif algorithm.lower() == "md5":
        actual = md5_file(path)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    return actual.lower() == expected_hash.lower().replace("0x", "")


def hash_to_bytes32(hash_hex: str) -> bytes:
    """Convert a hex hash string to raw 32 bytes (for Solidity ``bytes32``)."""
    clean = hash_hex[2:] if hash_hex.startswith("0x") else hash_hex
    if len(clean) != 64:
        raise ValueError(f"Expected 64 hex chars for bytes32, got {len(clean)}")
    return bytes.fromhex(clean)


def bytes32_to_hex(raw: bytes) -> str:
    """Convert raw bytes to a 0x-prefixed hex string."""
    return "0x" + raw.hex()


# ----------------------------------------------------------------------
# Backward-compatible class wrapper
# ----------------------------------------------------------------------

class HashCalculator:
    """Thin object wrapper preserving the historical static-method API.

    New code should prefer the module-level functions above.
    """

    @staticmethod
    def compute_sha256(file_path: Union[str, Path]) -> str:
        return sha256_file(file_path)

    @staticmethod
    def compute_sha256_from_bytes(data: bytes) -> str:
        return sha256_bytes(data)

    @staticmethod
    def compute_md5(file_path: Union[str, Path]) -> str:
        return md5_file(file_path)

    @staticmethod
    def verify_hash(
        file_path: Union[str, Path],
        expected_hash: str,
        algorithm: str = "sha256",
    ) -> bool:
        return verify_file_hash(file_path, expected_hash, algorithm)

    @staticmethod
    def hash_to_bytes32(hash_hex: str) -> bytes:
        return hash_to_bytes32(hash_hex)

    @staticmethod
    def bytes32_to_hex(raw: bytes) -> str:
        return bytes32_to_hex(raw)
