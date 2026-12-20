"""
Trainer registry -- maps string keys to ``BaseTrainer`` subclasses.

Trainers register themselves with the ``@register`` decorator.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Type

from anchor_ml.training.base import BaseTrainer

logger = logging.getLogger(__name__)

_REGISTRY: Dict[str, Type[BaseTrainer]] = {}


def register(key: str):
    """Class decorator: ``@register("sklearn/LogisticRegression")``."""
    def _wrap(cls: Type[BaseTrainer]):
        if key in _REGISTRY:
            logger.warning("Trainer key %r already registered – overwriting", key)
        _REGISTRY[key] = cls
        return cls
    return _wrap


def get_trainer(key: str, models_dir: str = "./models") -> BaseTrainer:
    """Instantiate a trainer by its registry key."""
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown trainer {key!r}. Available: {list(_REGISTRY)}"
        )
    return _REGISTRY[key](models_dir=models_dir)


def list_trainers() -> List[str]:
    """Return all registered trainer keys."""
    return sorted(_REGISTRY)


def get_trainer_class(key: str) -> Type[BaseTrainer]:
    """Return the trainer *class* without instantiating."""
    if key not in _REGISTRY:
        raise KeyError(f"Unknown trainer {key!r}. Available: {list(_REGISTRY)}")
    return _REGISTRY[key]
