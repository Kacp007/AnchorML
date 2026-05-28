"""Backward-compatible shim. The real implementation lives in ``core.hashing``."""

from core.hashing import (
    HashCalculator,
    sha256_bytes,
    sha256_text,
    sha256_file,
    sha256_texts,
    sha256_directory,
    sha256_path,
    sha256_json,
    canonical_json,
    verify_file_hash,
    hash_to_bytes32,
    bytes32_to_hex,
)

__all__ = [
    "HashCalculator",
    "sha256_bytes",
    "sha256_text",
    "sha256_file",
    "sha256_texts",
    "sha256_directory",
    "sha256_path",
    "sha256_json",
    "canonical_json",
    "verify_file_hash",
    "hash_to_bytes32",
    "bytes32_to_hex",
]
