"""
Salted inference hashes and their off-chain salt store.

An inference record commits to ``sha256(salt || text)`` for the query and for
the answer, each text with its own random 32-byte salt. Without the salt the
on-chain hash cannot be matched against a dictionary of likely texts (a
classifier's labels, templated queries). Two salts per record mean that
disclosing the answer does not expose the query, and equal texts do not show.

The salts live off-chain, one JSON file per record in
``ctx.state.record_salts`` (``record-salts/<network>/salt_<input_hash>.json``),
keyed by the salted input hash. That hash is unique and known before anything
is signed, so the file is written (and flushed to disk) before the record's
transaction is built, on every path, MetaMask included. To check a record,
read its ``input_hash`` on chain, or from a batch leaf, and look the salts up
by it.

Losing a salt file makes its record unverifiable; it never makes a check pass.
The files hold no texts.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

from anchor_ml.core.context import StateDir
from anchor_ml.core.hashing import (
    SALT_BYTES,
    hash_to_bytes32,
    new_salt,
    normalize_hash,
    sha256_salted_text,
)


class SaltNotFound(LookupError):
    """No salt file for a record: its texts cannot be checked."""


@dataclass(frozen=True)
class RecordSalts:
    input_salt: bytes
    output_salt: bytes

    @classmethod
    def new(cls) -> "RecordSalts":
        return cls(new_salt(), new_salt())

    @classmethod
    def from_hex(cls, input_salt: str, output_salt: str) -> "RecordSalts":
        """Salts as printed by ``infer`` or held in a salt file (``0x`` optional)."""
        return cls(parse_salt(input_salt), parse_salt(output_salt))

    @property
    def input_hex(self) -> str:
        return self.input_salt.hex()

    @property
    def output_hex(self) -> str:
        return self.output_salt.hex()

    def hashes(self, query: str, answer: str) -> Tuple[str, str]:
        """The record's ``(input_hash, output_hash)`` for these texts."""
        return (sha256_salted_text(self.input_salt, query),
                sha256_salted_text(self.output_salt, answer))


@dataclass(frozen=True)
class SaltedRecord:
    input_hash: str
    output_hash: str
    salts: RecordSalts


def parse_salt(value: str) -> bytes:
    try:
        return hash_to_bytes32(value)
    except ValueError:
        raise ValueError(f"A salt is {SALT_BYTES} bytes of hex ({2 * SALT_BYTES} characters)") from None


def salt_file_name(input_hash: str) -> str:
    return f"salt_{normalize_hash(input_hash)}.json"


def salt_record(query: str, answer: str) -> SaltedRecord:
    """Fresh salts and the salted hashes of one query/answer pair (no I/O)."""
    salts = RecordSalts.new()
    input_hash, output_hash = salts.hashes(query, answer)
    return SaltedRecord(input_hash, output_hash, salts)


def save_salts(state: StateDir, record: SaltedRecord, *, model_id: Optional[int] = None) -> Path:
    """Write the record's salt file atomically and flush it to disk.

    Called before the record's transaction is built: the chain alone cannot
    give the salts back.
    """
    path = state.path(salt_file_name(record.input_hash))
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "input_hash": normalize_hash(record.input_hash),
        "output_hash": normalize_hash(record.output_hash),
        "input_salt": record.salts.input_hex,
        "output_salt": record.salts.output_hex,
        "model_id": int(model_id) if model_id is not None else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    return path


def find_salts(state: StateDir, input_hash: str) -> Optional[RecordSalts]:
    """The salts of the record whose input hash is *input_hash*, if stored."""
    path = state.find(salt_file_name(input_hash))
    if path is None:
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    return RecordSalts.from_hex(doc["input_salt"], doc["output_salt"])


def load_salts(state: StateDir, input_hash: str) -> RecordSalts:
    salts = find_salts(state, input_hash)
    if salts is None:
        raise SaltNotFound(
            f"No salt file for input hash {normalize_hash(input_hash)[:16]}… "
            f"({state.primary.name}): the record's texts cannot be checked without "
            "its salts. Pass them explicitly if they were disclosed to you.")
    return salts


def record_hashes(state: StateDir, query: str, answer: str, stored_input_hash: str,
                  salts: Optional[RecordSalts] = None) -> Tuple[str, str]:
    """Recompute a stored record's hashes from its texts.

    *salts* as disclosed, or else looked up by the record's stored input hash.
    Raises :class:`SaltNotFound` when neither is available.
    """
    salts = salts or load_salts(state, stored_input_hash)
    return salts.hashes(query, answer)
