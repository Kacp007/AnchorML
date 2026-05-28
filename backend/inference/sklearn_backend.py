"""Inference backend for sklearn .joblib models."""

import logging
from pathlib import Path

import joblib
import numpy as np

from inference.base import BaseInferenceBackend, load_label_map
from inference.registry import register

logger = logging.getLogger(__name__)


@register("sklearn")
class SklearnBackend(BaseInferenceBackend):

    def infer(self, query: str, **kwargs) -> str:
        model_path = kwargs["model_path"]
        pipe = joblib.load(model_path)
        prediction = pipe.predict([query])[0]
        label_map = load_label_map(model_path)
        if np.isscalar(prediction):
            return label_map.get(int(prediction), str(prediction))
        return str(prediction)
