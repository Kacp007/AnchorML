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
    # Hex salts of the two hashes (``integrity/record_salts.py``).
    input_salt: str = ""
    output_salt: str = ""


class BaseInferenceBackend(ABC):
    """Interface for every inference backend."""

    @abstractmethod
    def infer(self, query: str, **kwargs) -> str:
        """Run inference and return the answer string."""
        ...


def _meta_candidates(path: Path):
    """Return the metadata file path(s) saved next to a trained model."""
    if path.suffix == ".joblib":
        return [path.with_suffix(".meta.json")]
    if path.is_dir():
        return [path / "training_meta.json"]
    return []


def load_training_meta(model_path: str) -> Dict:
    """Load the ``*.meta.json`` / ``training_meta.json`` written at train time.

    Returns an empty dict when no metadata is found or it cannot be parsed.
    """
    for meta_path in _meta_candidates(Path(model_path)):
        if meta_path.exists():
            try:
                return json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Failed to parse %s", meta_path)
    return {}


def load_task_type(model_path: str) -> str:
    """Best-effort task family for a locally-saved model (``""`` if unknown)."""
    return load_training_meta(model_path).get("task_type", "")


def load_label_map(model_path: str) -> Dict[int, str]:
    """Load the label map saved during training.

    Looks for a ``.meta.json`` sibling (sklearn) or a
    ``training_meta.json`` inside the model directory (HF).
    Falls back to ``{0: "negative", 1: "positive"}`` (the IMDb labels)
    when neither holds a valid map.
    """
    fallback: Dict[int, str] = {0: "negative", 1: "positive"}
    raw = load_training_meta(model_path).get("label_map")
    if raw:
        try:
            return {int(k): v for k, v in raw.items()}
        except Exception:
            logger.warning("Invalid label_map in metadata for %s, using fallback", model_path)
    return fallback
