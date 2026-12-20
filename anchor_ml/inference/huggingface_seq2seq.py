"""Inference backend for HuggingFace seq2seq models (e.g. FLAN-T5)."""

import logging
from typing import Optional

from anchor_ml.core.config import Config
from anchor_ml.inference.base import BaseInferenceBackend
from anchor_ml.inference.registry import register

logger = logging.getLogger(__name__)


@register("huggingface")
class HuggingFaceSeq2SeqBackend(BaseInferenceBackend):

    def __init__(self):
        self._tokenizer = None
        self._model = None
        self._loaded_id: Optional[str] = None

    def infer(self, query: str, **kwargs) -> str:
        # A local fine-tuned model dir (model_path) takes precedence over a Hub
        # id, so the same backend serves both the default FLAN-T5 and locally
        # trained seq2seq models.
        hf_model_id = kwargs.get("model_path") or kwargs.get("hf_model_id") or "google/flan-t5-small"
        hf_model_id = str(hf_model_id)
        if self._model is None or self._loaded_id != hf_model_id:
            self._load(hf_model_id)

        import torch

        inputs = self._tokenizer(
            query, return_tensors="pt", truncation=True, max_length=512,
        )
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=256)
        return self._tokenizer.decode(out[0], skip_special_tokens=True).strip()

    def _load(self, hf_model_id: str) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        logger.info("Loading HF seq2seq model %s", hf_model_id)
        kwargs = {}
        if Config.HUGGINGFACE_TOKEN:
            kwargs["token"] = Config.HUGGINGFACE_TOKEN
        self._tokenizer = AutoTokenizer.from_pretrained(hf_model_id, **kwargs)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(hf_model_id, **kwargs)
        self._model.eval()
        self._loaded_id = hf_model_id
