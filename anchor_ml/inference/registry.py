"""
Inference backend registry.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Type

from anchor_ml.inference.base import BaseInferenceBackend

logger = logging.getLogger(__name__)

_REGISTRY: Dict[str, Type[BaseInferenceBackend]] = {}


def register(key: str):
    """Class decorator: ``@register("local")``."""
    def _wrap(cls: Type[BaseInferenceBackend]):
        if key in _REGISTRY:
            logger.warning("Inference backend %r already registered – overwriting", key)
        _REGISTRY[key] = cls
        return cls
    return _wrap


def get_backend(key: str, **init_kwargs) -> BaseInferenceBackend:
    if key not in _REGISTRY:
        raise KeyError(f"Unknown inference backend {key!r}. Available: {list(_REGISTRY)}")
    return _REGISTRY[key](**init_kwargs)


def list_backends() -> List[str]:
    return sorted(_REGISTRY)
