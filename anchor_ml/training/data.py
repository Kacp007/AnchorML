"""
Shared dataset loading and hashing utilities for all trainers.
"""

import logging
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from datasets import load_dataset as _hf_load
from anchor_ml.core.hashing import sha256_json, sha256_json_lines

logger = logging.getLogger(__name__)

# Shuffle seed of every dataset slice; part of the dataset fingerprint.
DATASET_SEED = 42


def load_hf_dataset(name: str, split: str = "train", max_samples: int = 2000,
                    seed: int = DATASET_SEED):
    """Load a Hugging Face dataset, shuffle, and truncate to *max_samples*."""
    ds = _hf_load(name, split=split)
    ds = ds.shuffle(seed=seed).select(range(min(max_samples, len(ds))))
    return ds


def load_hf_dataset_dict(name: str, max_samples: int = 2000, eval_samples: int = 500,
                         seed: int = DATASET_SEED):
    """Load both ``train`` and ``test`` splits, shuffled and truncated."""
    ds = _hf_load(name)
    train_ds = ds["train"].shuffle(seed=seed).select(range(min(max_samples, len(ds["train"]))))
    eval_ds = ds["test"].shuffle(seed=seed).select(range(min(eval_samples, len(ds["test"]))))
    return train_ds, eval_ds


def dataset_fingerprint(
    splits: Mapping[str, Iterable[Sequence[Any]]], source: Mapping[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    """The dataset hash of a training run, and the descriptor it is the hash of.

    *splits* maps a split name (``train``, ``test``) to its rows in the order
    the trainer uses them: ``[text, label]`` for classification, ``[input,
    target]`` for seq2seq, ``[text]`` for a causal LM. Each split is hashed
    on its own (``sha256_json_lines``), so labels, targets and the train/test
    boundary all change the hash. *source* says how the rows were drawn
    (dataset name, columns, seed, sizes) and is hashed with them.

    The descriptor goes into the provenance manifest, so an auditor can check
    each split separately; the dataset hash is ``sha256_json(descriptor)``.
    """
    described: Dict[str, Dict[str, Any]] = {}
    for name, rows in splits.items():
        count = 0

        def counted(rows=rows):
            nonlocal count
            for row in rows:
                count += 1
                yield list(row)

        digest = sha256_json_lines(counted())
        described[name] = {"rows": count, "hash": digest}
    descriptor = {"source": dict(source), "splits": described}
    return sha256_json(descriptor), descriptor


def require_columns(dataset, selected: Dict[str, str]) -> None:
    """Fail fast when a configured column is absent from the loaded dataset.

    *selected* maps a hyper-parameter name to the column the user picked. The
    error names both, plus the columns that do exist, so a typo is fixed
    without reading the adapter source.
    """
    available = list(getattr(dataset, "column_names", []) or [])
    missing = {
        param: column for param, column in selected.items()
        if column not in available
    }
    if not missing:
        return
    detail = ", ".join(f"{param}='{column}'" for param, column in sorted(missing.items()))
    raise ValueError(
        f"Dataset has no column(s) for {detail}. "
        f"Available columns: {', '.join(available) or '(none)'}."
    )


# Share of a single-split slice that the sklearn trainers train on.
TRAIN_RATIO = 0.8


def train_test_split(texts, labels, ratio: float = TRAIN_RATIO) -> Tuple[List, List, List, List]:
    """Deterministic train/test split by index."""
    n = int(len(texts) * ratio)
    return texts[:n], texts[n:], labels[:n], labels[n:]
