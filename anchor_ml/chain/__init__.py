"""The chain gateway: every contract read and write, and wallet identities.

``BlockchainService`` (``service``) builds, signs and sends every write as a
``ContractCall``; ``wallet`` resolves browser-wallet transactions.
"""

from anchor_ml.chain.records import AuditRecord, BatchRecord, ChainEvents, InferenceRecord, ModelRecord
from anchor_ml.chain.service import BlockchainService
from anchor_ml.chain.transactions import (
    ContractCall,
    ReceiptTimeout,
    TransactionWouldRevert,
    TxReceiptInfo,
    canonical_calldata,
    receipt_cost,
    receipt_succeeded,
    to_hex,
    wait_for_receipt,
)

__all__ = [
    "AuditRecord",
    "BatchRecord",
    "ChainEvents",
    "BlockchainService",
    "ContractCall",
    "InferenceRecord",
    "ModelRecord",
    "ReceiptTimeout",
    "TransactionWouldRevert",
    "TxReceiptInfo",
    "canonical_calldata",
    "receipt_cost",
    "receipt_succeeded",
    "to_hex",
    "wait_for_receipt",
]
