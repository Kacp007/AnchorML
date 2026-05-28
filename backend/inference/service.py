"""
InferenceService -- thin orchestrator that delegates to registered backends,
hashes I/O, and optionally stores on-chain.
"""

import logging
from pathlib import Path
from typing import List, Optional

from config import Config
from hash_calculator import HashCalculator
from inference.base import InferenceResult
from inference import registry as _reg

logger = logging.getLogger(__name__)

# Ensure all backends are imported so decorators run.
import inference.sklearn_backend  # noqa: F401
import inference.huggingface_seq2seq  # noqa: F401
import inference.huggingface_clf  # noqa: F401
import inference.openai_backend  # noqa: F401


class InferenceService:
    """Public API -- drop-in replacement for the old monolith."""

    def __init__(self, blockchain_service=None):
        self._blockchain = blockchain_service
        self._hash = HashCalculator()
        self._backend_cache: dict = {}

    def run(
        self,
        query: str,
        model_id: int = 1,
        backend: str = "huggingface",
        store_on_chain: bool = True,
        hf_model_id: str = "google/flan-t5-small",
        local_model_path: str = "",
    ) -> InferenceResult:
        answer = self._dispatch(query, backend, hf_model_id, local_model_path)

        input_hash = self._hash.compute_sha256_from_bytes(query.encode("utf-8"))
        output_hash = self._hash.compute_sha256_from_bytes(answer.encode("utf-8"))

        tx_hash = None
        record_id = None
        if store_on_chain and self._blockchain:
            result = self._blockchain.store_inference(model_id, input_hash, output_hash)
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
        self, record_id: int, original_query: str, original_answer: str,
    ) -> bool:
        if not self._blockchain:
            raise RuntimeError("Blockchain service not configured")
        input_hash = self._hash.compute_sha256_from_bytes(original_query.encode("utf-8"))
        output_hash = self._hash.compute_sha256_from_bytes(original_answer.encode("utf-8"))
        return self._blockchain.verify_inference(record_id, input_hash, output_hash)

    @staticmethod
    def list_local_models() -> List[str]:
        models_dir = Path(Config.MODELS_DIR)
        if not models_dir.exists():
            return []
        results = []
        for p in sorted(models_dir.iterdir()):
            if p.suffix == ".joblib" and p.is_file():
                results.append(p.name)
            elif p.is_dir() and (p / "config.json").exists():
                results.append(p.name)
        return results

    # ------------------------------------------------------------------

    def _dispatch(self, query: str, backend: str, hf_model_id: str, local_model_path: str) -> str:
        if backend == "local":
            return self._infer_local(query, local_model_path)

        be = self._get_or_create_backend(backend)
        return be.infer(query, hf_model_id=hf_model_id)

    def _infer_local(self, query: str, model_path: str) -> str:
        path = Path(model_path)
        if not path.exists():
            path = Path(Config.MODELS_DIR) / model_path
        if not path.exists():
            raise FileNotFoundError(f"Local model not found: {model_path}")

        if path.suffix == ".joblib":
            be = self._get_or_create_backend("sklearn")
        elif path.is_dir():
            be = self._get_or_create_backend("huggingface_clf")
        else:
            raise ValueError(f"Unsupported model format: {path}")

        return be.infer(query, model_path=str(path))

    def _get_or_create_backend(self, key: str):
        if key not in self._backend_cache:
            self._backend_cache[key] = _reg.get_backend(key)
        return self._backend_cache[key]
