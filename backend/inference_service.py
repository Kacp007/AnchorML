"""
Inference Service
Runs AI inference (Hugging Face local model or OpenAI API),
hashes the query + response and records them on-chain.
"""

import logging
from dataclasses import dataclass
from typing import Optional

from hash_calculator import HashCalculator
from config import Config

logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    question: str
    answer: str
    input_hash: str
    output_hash: str
    tx_hash: Optional[str] = None
    record_id: Optional[int] = None


class InferenceService:
    """Provides two backends for text generation / Q&A."""

    def __init__(self, blockchain_service=None):
        self._blockchain = blockchain_service
        self._hash = HashCalculator()
        self._hf_pipeline = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        query: str,
        model_id: str = "local-hf",
        backend: str = "huggingface",
        store_on_chain: bool = True,
    ) -> InferenceResult:
        """
        Execute inference, hash I/O, optionally store on blockchain.

        backend: "huggingface" | "openai"
        """
        if backend == "openai":
            answer = self._infer_openai(query)
        else:
            answer = self._infer_huggingface(query)

        input_hash = self._hash.compute_sha256_from_bytes(query.encode("utf-8"))
        output_hash = self._hash.compute_sha256_from_bytes(answer.encode("utf-8"))

        tx_hash = None
        record_id = None

        if store_on_chain and self._blockchain:
            result = self._blockchain.store_inference(
                model_id, input_hash, output_hash
            )
            tx_hash = result["tx_hash"]
            record_id = result["record_id"]

        return InferenceResult(
            question=query,
            answer=answer,
            input_hash=input_hash,
            output_hash=output_hash,
            tx_hash=tx_hash,
            record_id=record_id,
        )

    def verify(
        self, record_id: int, original_query: str, original_answer: str
    ) -> bool:
        """Recalculate hashes and compare against the on-chain record."""
        if not self._blockchain:
            raise RuntimeError("Blockchain service not configured")

        input_hash = self._hash.compute_sha256_from_bytes(
            original_query.encode("utf-8")
        )
        output_hash = self._hash.compute_sha256_from_bytes(
            original_answer.encode("utf-8")
        )
        return self._blockchain.verify_inference(record_id, input_hash, output_hash)

    # ------------------------------------------------------------------
    # Hugging Face
    # ------------------------------------------------------------------

    def _infer_huggingface(self, query: str) -> str:
        if self._hf_pipeline is None:
            self._load_hf_pipeline()
        result = self._hf_pipeline(query, max_new_tokens=256)
        return result[0]["generated_text"].strip()

    def _load_hf_pipeline(self) -> None:
        from transformers import pipeline as hf_pipeline

        logger.info("Loading Hugging Face text2text-generation pipeline")
        kwargs = {}
        if Config.HUGGINGFACE_TOKEN:
            kwargs["token"] = Config.HUGGINGFACE_TOKEN
        self._hf_pipeline = hf_pipeline(
            "text2text-generation",
            model="google/flan-t5-small",
            **kwargs,
        )

    # ------------------------------------------------------------------
    # OpenAI
    # ------------------------------------------------------------------

    def _infer_openai(self, query: str) -> str:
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
