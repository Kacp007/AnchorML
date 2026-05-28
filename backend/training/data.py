"""
Shared dataset loading and hashing utilities for all trainers.
"""

import logging
from typing import List, Tuple

from datasets import load_dataset as _hf_load
from core.hashing import sha256_texts

logger = logging.getLogger(__name__)


def load_hf_dataset(name: str, split: str = "train", max_samples: int = 2000, seed: int = 42):
    """Load a Hugging Face dataset, shuffle, and truncate to *max_samples*."""
    ds = _hf_load(name, split=split)
    ds = ds.shuffle(seed=seed).select(range(min(max_samples, len(ds))))
    return ds


def load_hf_dataset_dict(name: str, max_samples: int = 2000, eval_samples: int = 500, seed: int = 42):
    """Load both ``train`` and ``test`` splits, shuffled and truncated."""
    ds = _hf_load(name)
    train_ds = ds["train"].shuffle(seed=seed).select(range(min(max_samples, len(ds["train"]))))
    eval_ds = ds["test"].shuffle(seed=seed).select(range(min(eval_samples, len(ds["test"]))))
    return train_ds, eval_ds


def compute_dataset_hash(texts) -> str:
    """SHA-256 over newline-joined texts."""
    return sha256_texts(texts)


def train_test_split(texts, labels, ratio: float = 0.8) -> Tuple[List, List, List, List]:
    """Deterministic train/test split by index."""
    n = int(len(texts) * ratio)
    return texts[:n], texts[n:], labels[:n], labels[n:]
