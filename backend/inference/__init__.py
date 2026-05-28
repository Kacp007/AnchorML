"""
inference -- pluggable inference backends.

Public API::

    from inference import InferenceResult, InferenceService
"""

from inference.base import InferenceResult
from inference.service import InferenceService

__all__ = ["InferenceResult", "InferenceService"]
