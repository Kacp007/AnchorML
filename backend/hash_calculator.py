"""
Hash Calculator
Computes cryptographic hashes of AI models and arbitrary data for
on-chain verification.
"""

import hashlib
import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)


class HashCalculator:
    """Calculates cryptographic hashes for AI model files and byte data."""

    @staticmethod
    def compute_sha256(file_path: Union[str, Path]) -> str:
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(block)
        digest = sha256_hash.hexdigest()
        logger.debug("SHA256(%s) = %s", file_path, digest)
        return digest

    @staticmethod
    def compute_sha256_from_bytes(data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        logger.debug("SHA256(bytes[%d]) = %s", len(data), digest)
        return digest

    @staticmethod
    def compute_md5(file_path: Union[str, Path]) -> str:
        md5_hash = hashlib.md5()
        with open(file_path, "rb") as f:
            for block in iter(lambda: f.read(4096), b""):
                md5_hash.update(block)
        digest = md5_hash.hexdigest()
        logger.debug("MD5(%s) = %s", file_path, digest)
        return digest

    @staticmethod
    def verify_hash(
        file_path: Union[str, Path],
        expected_hash: str,
        algorithm: str = "sha256",
    ) -> bool:
        if algorithm.lower() == "sha256":
            actual = HashCalculator.compute_sha256(file_path)
        elif algorithm.lower() == "md5":
            actual = HashCalculator.compute_md5(file_path)
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        return actual.lower() == expected_hash.lower()

    @staticmethod
    def hash_to_bytes32(hash_hex: str) -> bytes:
        """Convert a hex hash string to raw 32 bytes (for Solidity bytes32)."""
        if hash_hex.startswith("0x"):
            hash_hex = hash_hex[2:]
        return bytes.fromhex(hash_hex)

    @staticmethod
    def bytes32_to_hex(raw: bytes) -> str:
        """Convert raw bytes to a 0x-prefixed hex string."""
        return "0x" + raw.hex()
