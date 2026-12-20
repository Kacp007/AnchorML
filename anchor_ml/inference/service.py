"""
InferenceService -- thin orchestrator that delegates to registered backends,
hashes I/O, and optionally stores on-chain.
"""

import logging
from pathlib import Path
from typing import List, Optional

from anchor_ml.core.config import Config
from anchor_ml.core.hashing import sha256_text
from anchor_ml.inference.base import InferenceResult, load_task_type
from anchor_ml.inference import registry as _reg

logger = logging.getLogger(__name__)

# Ensure all backends are imported so decorators run.
import anchor_ml.inference.sklearn_backend  # noqa: F401
import anchor_ml.inference.huggingface_seq2seq # noqa: F401
import anchor_ml.inference.huggingface_clf  # noqa: F401
import anchor_ml.inference.huggingface_causal_lm  # noqa: F401
import anchor_ml.inference.openai_backend  # noqa: F401


class InferenceService:
    """Public API -- drop-in replacement for the old monolith."""

    def __init__(self, blockchain_service=None):
        self._blockchain = blockchain_service
        self._backend_cache: dict = {}

    def infer(
        self,
        query: str,
        *,
        backend: str = "huggingface",
        hf_model_id: str = "google/flan-t5-small",
        local_model_path: str = "",
        openai_model: Optional[str] = None,
    ) -> str:
        """The model's answer to *query*: no hashing, nothing stored.

        ``backend="local"`` runs the model at *local_model_path* with the
        backend its format and training metadata call for.
        """
        return self._dispatch(query, backend, hf_model_id, local_model_path, openai_model)

    def run(
        self,
        query: str,
        model_id: int = 1,
        backend: str = "huggingface",
        store_on_chain: bool = True,
        hf_model_id: str = "google/flan-t5-small",
        local_model_path: str = "",
        openai_model: Optional[str] = None,
    ) -> InferenceResult:
        """Answer *query*, hash both texts and, if asked, anchor the record."""
        answer = self.infer(
            query,
            backend=backend,
            hf_model_id=hf_model_id,
            local_model_path=local_model_path,
            openai_model=openai_model,
        )

        input_hash = sha256_text(query)
        output_hash = sha256_text(answer)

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
        input_hash = sha256_text(original_query)
        output_hash = sha256_text(original_answer)
        return self._blockchain.verify_inference(record_id, input_hash, output_hash)

    @staticmethod
    def list_local_models() -> List[str]:
        """Trained models of the active network (namespaced first)."""
        results: List[str] = []
        for models_dir in Config.CONTEXT.state.models.read_dirs():
            if not models_dir.is_dir():
                continue
            for p in sorted(models_dir.iterdir()):
                if p.name in results:
                    continue
                if p.suffix == ".joblib" and p.is_file():
                    results.append(p.name)
                elif p.is_dir() and (p / "config.json").exists():
                    results.append(p.name)
        return results

    # ------------------------------------------------------------------

    def _dispatch(
        self,
        query: str,
        backend: str,
        hf_model_id: str,
        local_model_path: str,
        openai_model: Optional[str] = None,
    ) -> str:
        if backend == "local":
            return self._infer_local(query, local_model_path)

        be = self._get_or_create_backend(backend)
        return be.infer(query, hf_model_id=hf_model_id, openai_model=openai_model)

    def _infer_local(self, query: str, model_path: str) -> str:
        path = Path(model_path)
        if not path.exists():
            path = Config.CONTEXT.state.models.resolve(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Local model not found: {model_path}")

        if path.suffix == ".joblib":
            return self._get_or_create_backend("sklearn").infer(query, model_path=str(path))

        if not path.is_dir():
            raise ValueError(f"Unsupported model format: {path}")

        # Dispatch HF model directories by the task recorded at training time so
        # seq2seq / causal-LM models are not mis-loaded as classifiers.
        task = load_task_type(str(path))
        if task == "text2text-generation":
            return self._get_or_create_backend("huggingface").infer(query, model_path=str(path))
        if task == "text-generation":
            return self._get_or_create_backend("huggingface_causal").infer(query, model_path=str(path))
        # Default (incl. classification models, which omit task_type in meta).
        return self._get_or_create_backend("huggingface_clf").infer(query, model_path=str(path))

    def _get_or_create_backend(self, key: str):
        if key not in self._backend_cache:
            self._backend_cache[key] = _reg.get_backend(key)
        return self._backend_cache[key]
