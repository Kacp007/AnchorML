"""Inference backend for sklearn .joblib models."""

import logging
from pathlib import Path

import joblib
import numpy as np

from anchor_ml.inference import model_cache
from anchor_ml.inference.base import BaseInferenceBackend, load_label_map
from anchor_ml.inference.registry import register

logger = logging.getLogger(__name__)


@register("sklearn")
class SklearnBackend(BaseInferenceBackend):

    def infer(self, query: str, **kwargs) -> str:
        model_path = kwargs["model_path"]
        # The label map lives in the .meta.json sibling, so it is part of the key.
        meta = Path(model_path).with_suffix(".meta.json")
        pipe, label_map = model_cache.cached(
            "sklearn", [model_path, meta],
            lambda: (joblib.load(model_path), load_label_map(model_path)))
        prediction = pipe.predict([query])[0]
        if np.isscalar(prediction):
            return label_map.get(int(prediction), str(prediction))
        return str(prediction)
