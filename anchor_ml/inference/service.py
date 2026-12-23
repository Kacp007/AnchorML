"""
InferenceService -- thin orchestrator that delegates to registered backends,
hashes I/O with fresh salts, and optionally stores on-chain.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# Importing the backends runs their @register decorators.
import anchor_ml.inference.huggingface_causal_lm  # noqa: F401
import anchor_ml.inference.huggingface_clf  # noqa: F401
import anchor_ml.inference.huggingface_seq2seq  # noqa: F401
import anchor_ml.inference.openai_backend  # noqa: F401
import anchor_ml.inference.sklearn_backend  # noqa: F401
from anchor_ml.core.config import Config
from anchor_ml.core.context import StateDir
from anchor_ml.inference import model_cache
from anchor_ml.inference import registry as _reg
from anchor_ml.inference.base import InferenceResult, load_task_type
from anchor_ml.integrity.record_salts import (
    RecordSalts,
    record_hashes,
    salt_record,
    save_salts,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecordCheck:
    """A stored record checked against texts: the recomputed hashes and the
    chain's verdict (``verifyRecord``)."""

    record: object
    input_hash: str
    output_hash: str
    passed: bool


class InferenceService:
    """Public API -- drop-in replacement for the old monolith."""

    def __init__(self, blockchain_service=None, *, salt_store: Optional[StateDir] = None):
        self._blockchain = blockchain_service
        self._backend_cache: dict = {}
        self._salt_store = salt_store

    @property
    def salt_store(self) -> StateDir:
        """Where record salts are kept: the active network's, unless given."""
        return self._salt_store or Config.CONTEXT.state.record_salts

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
        """Answer *query*, hash both texts with fresh salts and, if asked,
        anchor the record.

        The salt file is written before any transaction exists, also when
        *store_on_chain* is False: the app's wallet path signs the record
        afterwards, and the chain alone cannot give the salts back.
        """
        answer = self.infer(
            query,
            backend=backend,
            hf_model_id=hf_model_id,
            local_model_path=local_model_path,
            openai_model=openai_model,
        )

        salted = salt_record(query, answer)
        save_salts(self.salt_store, salted, model_id=model_id)

        tx_hash = None
        record_id = None
        if store_on_chain and self._blockchain:
            result = self._blockchain.store_inference(model_id, salted.input_hash, salted.output_hash)
            tx_hash = result["tx_hash"]
            record_id = result["record_id"]

        return InferenceResult(
            question=query,
            answer=answer,
            input_hash=salted.input_hash,
            output_hash=salted.output_hash,
            tx_hash=tx_hash,
            record_id=record_id,
            input_salt=salted.salts.input_hex,
            output_salt=salted.salts.output_hex,
        )

    def check(
        self, record_id: int, original_query: str, original_answer: str,
        salts: Optional[RecordSalts] = None,
    ) -> RecordCheck:
        """Recompute record *record_id*'s hashes from its texts and ask the chain.

        *salts* as disclosed by the record's owner; by default they are looked
        up by the record's stored input hash (``SaltNotFound`` if absent).
        """
        if not self._blockchain:
            raise RuntimeError("Blockchain service not configured")
        record = self._blockchain.get_inference(int(record_id))
        input_hash, output_hash = record_hashes(
            self.salt_store, original_query, original_answer, record.input_hash, salts)
        passed = self._blockchain.verify_inference(record_id, input_hash, output_hash)
        return RecordCheck(record, input_hash, output_hash, bool(passed))

    def verify(
        self, record_id: int, original_query: str, original_answer: str,
        salts: Optional[RecordSalts] = None,
    ) -> bool:
        return self.check(record_id, original_query, original_answer, salts).passed

    @staticmethod
    def clear_model_cache() -> None:
        """Forget every loaded local model: the next local inference loads
        its model from disk again (``inference/model_cache.py``)."""
        model_cache.clear()

    @staticmethod
    def list_local_models() -> List[str]:
        """Trained models of the active network."""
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
