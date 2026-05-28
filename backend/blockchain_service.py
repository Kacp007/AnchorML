"""Backward-compatible shim. The real implementation lives in ``core.blockchain``."""

from core.blockchain import (
    BlockchainService,
    ModelRecord,
    AuditRecord,
    InferenceRecord,
    TxReceiptInfo,
)

__all__ = [
    "BlockchainService",
    "ModelRecord",
    "AuditRecord",
    "InferenceRecord",
    "TxReceiptInfo",
]
