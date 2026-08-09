"""
core -- shared infrastructure: configuration, canonical hashing, presentation
rules, and the blockchain service. These are the lowest-level building blocks
the rest of the backend depends on.
"""

from core.config import Config
from core.blockchain import (
    BlockchainService,
    ModelRecord,
    AuditRecord,
    InferenceRecord,
    TxReceiptInfo,
)
from core import formatting, hashing

__all__ = [
    "Config",
    "BlockchainService",
    "ModelRecord",
    "AuditRecord",
    "InferenceRecord",
    "TxReceiptInfo",
    "formatting",
    "hashing",
]
