"""Inference backend for locally-saved HuggingFace classification models."""

import logging
from pathlib import Path

from inference.base import BaseInferenceBackend, load_label_map
from inference.registry import register

logger = logging.getLogger(__name__)


@register("huggingface_clf")
class HuggingFaceClfBackend(BaseInferenceBackend):

    def infer(self, query: str, **kwargs) -> str:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = kwargs["model_path"]
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        model.eval()

        inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            logits = model(**inputs).logits
        pred = int(torch.argmax(logits, dim=-1).item())

        label_map = load_label_map(model_dir)
        return label_map.get(pred, str(pred))
