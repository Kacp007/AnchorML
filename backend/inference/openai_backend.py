"""Inference backend for OpenAI ChatGPT API."""

import logging

from config import Config
from inference.base import BaseInferenceBackend
from inference.registry import register

logger = logging.getLogger(__name__)


@register("openai")
class OpenAIBackend(BaseInferenceBackend):

    def infer(self, query: str, **kwargs) -> str:
        if not Config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set in environment")

        from openai import OpenAI

        client = OpenAI(api_key=Config.OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": query}],
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()
