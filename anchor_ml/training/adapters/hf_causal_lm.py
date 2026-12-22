"""
HuggingFace causal language-model fine-tuning adapter (e.g. GPT-2, distilgpt2).

Fine-tunes on the raw text column with a standard next-token objective. This
demonstrates that the unified pipeline supports generative models, not only
classifiers.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from anchor_ml.training.adapters.hf_common import discard_trainer_checkpoints, maybe_push
from anchor_ml.training.base import BaseTrainer, TrainingResult
from anchor_ml.training.data import (
    DATASET_SEED,
    dataset_fingerprint,
    load_hf_dataset,
    require_columns,
)
from anchor_ml.training.registry import register

logger = logging.getLogger(__name__)


@register("huggingface/causal-lm")
class HuggingFaceCausalLMTrainer(BaseTrainer):

    @property
    def trainer_type(self) -> str:
        return "huggingface/causal-lm"

    @property
    def task_type(self) -> str:
        return "text-generation"

    @property
    def framework(self) -> str:
        return "transformers"

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {
            "base_model": "distilgpt2",
            "epochs": 1,
            "batch_size": 2,
            "learning_rate": 5e-5,
            "block_size": 128,
            "text_column": "text",
        }

    def train(
        self,
        dataset_name: str = "imdb",
        max_samples: int = 500,
        model_name: str = "hf_causal_lm",
        model_version: str = "1.0.0",
        push_to_hub: bool = False,
        hub_repo_id: Optional[str] = None,
        hub_token: Optional[str] = None,
        **kwargs,
    ) -> TrainingResult:
        import math

        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer as HFTrainer,
            TrainingArguments,
        )

        merged = {**self.default_params(), **kwargs}
        base_model = merged["base_model"]
        text_col = merged["text_column"]
        block_size = merged["block_size"]

        logger.info(
            "Fine-tuning causal LM %s on %s (%d samples)",
            base_model, dataset_name, max_samples,
        )

        ds = load_hf_dataset(dataset_name, split="train", max_samples=max_samples)
        require_columns(ds, {"text_column": text_col})
        # One split: the causal LM has no held-out set.
        dataset_hash, dataset = dataset_fingerprint(
            {"train": ([str(x)] for x in ds[text_col])},
            {"name": dataset_name, "hf_split": "train", "seed": DATASET_SEED,
             "max_samples": max_samples, "columns": {"text": text_col}},
        )

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        def tokenize(batch):
            return tokenizer(
                [str(x) for x in batch[text_col]],
                truncation=True, max_length=block_size, padding="max_length",
            )

        tok = ds.map(tokenize, batched=True, remove_columns=ds.column_names)

        model = AutoModelForCausalLM.from_pretrained(base_model)
        model.resize_token_embeddings(len(tokenizer))
        out_dir = self.models_dir / f"{model_name}_v{model_version}"

        params: Dict[str, Any] = {
            "base_model": base_model,
            "dataset": dataset_name,
            "max_samples": max_samples,
            "epochs": merged["epochs"],
            "batch_size": merged["batch_size"],
            "learning_rate": merged["learning_rate"],
            "block_size": block_size,
            "text_column": text_col,
        }
        params_hash = self._params_hash(params)

        training_args = TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=merged["epochs"],
            per_device_train_batch_size=merged["batch_size"],
            learning_rate=merged["learning_rate"],
            save_strategy="no",
            logging_steps=50,
            report_to="none",
        )

        collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
        trainer = HFTrainer(
            model=model,
            args=training_args,
            train_dataset=tok,
            data_collator=collator,
        )
        train_out = trainer.train()
        train_loss = float(getattr(train_out, "training_loss", 0.0) or 0.0)
        perplexity = float(math.exp(train_loss)) if train_loss else 0.0

        trainer.save_model(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        self._save_metadata(
            out_dir / "training_meta.json",
            {"trainer_type": self.trainer_type, "task_type": self.task_type},
        )

        discard_trainer_checkpoints(out_dir)
        model_hash = self._hash_directory(out_dir)
        artifact_uri = maybe_push(
            out_dir, push_to_hub, hub_repo_id, hub_token, fallback_uri=str(out_dir)
        )

        logger.info("Causal LM training complete - loss=%.4f", train_loss)

        return TrainingResult(
            model_path=str(out_dir),
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            dataset=dataset,
            training_params=params,
            training_params_hash=params_hash,
            accuracy=0.0,
            f1=0.0,
            model_name=model_name,
            model_version=model_version,
            model_type=f"transformers/{base_model}",
            task_type=self.task_type,
            framework=self.framework,
            base_model=base_model,
            artifact_uri=artifact_uri,
            metrics={"train_loss": train_loss, "perplexity": perplexity},
            label_map=None,
        )
