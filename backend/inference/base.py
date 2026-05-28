"""
Base classes for the inference subsystem.
"""

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    question: str
    answer: str
    input_hash: str
    output_hash: str
    tx_hash: Optional[str] = None
    record_id: Optional[int] = None


class BaseInferenceBackend(ABC):
    """Interface for every inference backend."""

    @abstractmethod
    def infer(self, query: str, **kwargs) -> str:
        """Run inference and return the answer string."""
        ...


def load_label_map(model_path: str) -> Dict[int, str]:
    """Load the label map saved during training.

    Looks for a ``.meta.json`` sibling (sklearn) or a
    ``training_meta.json`` inside the model directory (HF).
    Falls back to ``{0: "negative", 1: "positive"}`` for
    backward compatibility with models trained before the refactor.
    """
    path = Path(model_path)
    fallback: Dict[int, str] = {0: "negative", 1: "positive"}

    candidates = []
    if path.suffix == ".joblib":
        candidates.append(path.with_suffix(".meta.json"))
    elif path.is_dir():
        candidates.append(path / "training_meta.json")

    for meta_path in candidates:
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                raw = data.get("label_map", {})
                return {int(k): v for k, v in raw.items()}
            except Exception:
                logger.warning("Failed to parse %s, using fallback labels", meta_path)

    return fallback
