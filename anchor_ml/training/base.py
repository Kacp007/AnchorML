"""
Base classes for the training subsystem.

Every training adapter inherits from ``BaseTrainer`` and returns a
``TrainingResult``. The result carries everything needed to register full
provenance on-chain and off-chain: artifact hash + URI, dataset fingerprint,
canonical parameter hash, evaluation metrics, and the capturing environment.
"""

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from anchor_ml.core.hashing import sha256_directory, sha256_json, sha256_path

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Outcome of a training run, including provenance fields.

    ``artifact_uri`` points to where the model lives (local path or
    ``repo_id@revision`` on the Hugging Face Hub). ``metrics`` holds all
    evaluation numbers; ``accuracy`` (stored on chain) and ``f1`` are also
    fields of their own.
    """

    model_path: str
    model_hash: str
    # sha256_json(dataset), see training/data.py:dataset_fingerprint.
    dataset_hash: str
    training_params: Dict[str, Any]
    training_params_hash: str
    accuracy: float
    f1: float
    model_name: str
    model_version: str
    model_type: str
    # Provenance extensions
    task_type: str = ""
    framework: str = ""
    base_model: str = ""
    artifact_uri: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)
    label_map: Optional[Dict[int, str]] = None
    # Dataset descriptor: source and per-split row counts and hashes.
    dataset: Optional[Dict[str, Any]] = None
    training_total_ms: float = 0.0
    training_started_at: str = ""
    training_completed_at: str = ""


class BaseTrainer(ABC):
    """Interface that every training adapter must implement."""

    def __init__(self, models_dir: str = "./models"):
        # Resolve to an absolute path so artifact URIs are reproducible and
        # verifiable regardless of the process working directory.
        self.models_dir = Path(models_dir).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def train(
        self,
        dataset_name: str,
        max_samples: int,
        model_name: str,
        model_version: str,
        **kwargs,
    ) -> TrainingResult:
        ...

    @property
    @abstractmethod
    def trainer_type(self) -> str:
        """Unique slug such as ``sklearn/LogisticRegression``."""
        ...

    @property
    @abstractmethod
    def task_type(self) -> str:
        """Task family, e.g. ``text-classification`` or ``text-generation``."""
        ...

    @property
    @abstractmethod
    def framework(self) -> str:
        """Backing framework, e.g. ``sklearn`` or ``transformers``."""
        ...

    @classmethod
    @abstractmethod
    def default_params(cls) -> Dict[str, Any]:
        """Default hyper-parameters exposed to the UI / CLI.

        A classmethod so callers can read defaults without instantiating a
        trainer (which would otherwise touch the filesystem).
        """
        ...

    # ------------------------------------------------------------------
    # Shared helpers (canonical hashing lives in core.hashing)
    # ------------------------------------------------------------------

    @staticmethod
    def _artifact_hash(path: Path) -> str:
        """Hash a saved model whether it is a single file or a directory."""
        return sha256_path(path)

    @staticmethod
    def _hash_directory(directory: Path) -> str:
        return sha256_directory(directory)

    @staticmethod
    def _params_hash(params: dict) -> str:
        return sha256_json(params)

    @staticmethod
    def _save_metadata(path: Path, metadata: dict) -> None:
        path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @staticmethod
    def _build_label_map(labels) -> Dict[int, str]:
        try:
            unique = sorted(set(int(label) for label in labels))
            return {index: str(index) for index in unique}
        except (TypeError, ValueError):
            # Non-numeric label columns (allowed for sklearn) keep their text.
            names = sorted({str(label) for label in labels})
            return {index: name for index, name in enumerate(names)}
