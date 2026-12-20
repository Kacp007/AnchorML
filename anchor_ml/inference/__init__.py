"""
inference -- pluggable inference backends.

Public API::

    from anchor_ml.inference import InferenceResult, InferenceService
"""

from anchor_ml.inference.base import InferenceResult
from anchor_ml.inference.service import InferenceService

__all__ = ["InferenceResult", "InferenceService"]
