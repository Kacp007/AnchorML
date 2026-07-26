"""Inference backend for OpenAI ChatGPT API."""

import logging

from core.config import Config
from inference.base import BaseInferenceBackend
from inference.registry import register

logger = logging.getLogger(__name__)


@register("openai")
class OpenAIBackend(BaseInferenceBackend):

    def infer(self, query: str, **kwargs) -> str:
        if not Config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set in environment")

        from openai import OpenAI

        model = (kwargs.get("openai_model") or "").strip() or Config.OPENAI_MODEL

        client = OpenAI(api_key=Config.OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": query}],
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()
