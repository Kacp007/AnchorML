"""Inference backend for HuggingFace seq2seq models (e.g. FLAN-T5)."""

import logging
from pathlib import Path

from anchor_ml.core.config import Config
from anchor_ml.inference import model_cache
from anchor_ml.inference.base import BaseInferenceBackend
from anchor_ml.inference.registry import register

logger = logging.getLogger(__name__)


@register("huggingface")
class HuggingFaceSeq2SeqBackend(BaseInferenceBackend):

    def infer(self, query: str, **kwargs) -> str:
        # A local fine-tuned model dir (model_path) takes precedence over a Hub
        # id, so the same backend serves both the default FLAN-T5 and locally
        # trained seq2seq models.
        hf_model_id = kwargs.get("model_path") or kwargs.get("hf_model_id") or "google/flan-t5-small"
        hf_model_id = str(hf_model_id)
        # A local folder is keyed by its files; a Hub id by the id alone.
        local = Path(hf_model_id)
        key = [local] if local.exists() else []
        tokenizer, model = model_cache.cached(
            "huggingface", key, lambda: self._load(hf_model_id), tag=hf_model_id)

        import torch

        inputs = tokenizer(
            query, return_tensors="pt", truncation=True, max_length=512,
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256)
        return tokenizer.decode(out[0], skip_special_tokens=True).strip()

    @staticmethod
    def _load(hf_model_id: str):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        logger.info("Loading HF seq2seq model %s", hf_model_id)
        kwargs = {}
        if Config.HUGGINGFACE_TOKEN:
            kwargs["token"] = Config.HUGGINGFACE_TOKEN
        tokenizer = AutoTokenizer.from_pretrained(hf_model_id, **kwargs)
        model = AutoModelForSeq2SeqLM.from_pretrained(hf_model_id, **kwargs)
        model.eval()
        return tokenizer, model
