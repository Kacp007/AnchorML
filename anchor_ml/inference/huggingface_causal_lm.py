"""Inference backend for locally-saved HuggingFace causal-LM models (GPT-2…)."""

import logging

from anchor_ml.inference import model_cache
from anchor_ml.inference.base import BaseInferenceBackend
from anchor_ml.inference.registry import register

logger = logging.getLogger(__name__)


@register("huggingface_causal")
class HuggingFaceCausalBackend(BaseInferenceBackend):
    """Greedy text continuation from a fine-tuned causal language model."""

    def infer(self, query: str, **kwargs) -> str:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_dir = kwargs["model_path"]

        def load():
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
            model = AutoModelForCausalLM.from_pretrained(str(model_dir))
            model.eval()
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            return tokenizer, model

        tokenizer, model = model_cache.cached("huggingface_causal", [model_dir], load)

        inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=128,
                pad_token_id=tokenizer.pad_token_id,
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        # Return only the continuation, not the echoed prompt.
        return text[len(query):].strip() if text.startswith(query) else text.strip()
