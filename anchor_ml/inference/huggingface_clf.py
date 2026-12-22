"""Inference backend for locally-saved HuggingFace classification models."""

import logging

from anchor_ml.inference import model_cache
from anchor_ml.inference.base import BaseInferenceBackend, load_label_map
from anchor_ml.inference.registry import register

logger = logging.getLogger(__name__)


@register("huggingface_clf")
class HuggingFaceClfBackend(BaseInferenceBackend):

    def infer(self, query: str, **kwargs) -> str:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = kwargs["model_path"]

        def load():
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
            model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
            model.eval()
            return tokenizer, model, load_label_map(model_dir)

        tokenizer, model, label_map = model_cache.cached("huggingface_clf", [model_dir], load)

        inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            logits = model(**inputs).logits
        pred = int(torch.argmax(logits, dim=-1).item())
        return label_map.get(pred, str(pred))
