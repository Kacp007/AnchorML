"""
HuggingFace seq2seq fine-tuning adapter (text-to-text, e.g. T5 / FLAN-T5).

Works on any dataset exposing a source and a target text column. For
classification-style datasets the integer label is stringified into the
target, which lets a single mechanism cover a wide range of models.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from anchor_ml.training.adapters.hf_common import discard_trainer_checkpoints, maybe_push
from anchor_ml.training.base import BaseTrainer, TrainingResult
from anchor_ml.training.data import (
    DATASET_SEED,
    dataset_fingerprint,
    load_hf_dataset_dict,
    require_columns,
)
from anchor_ml.training.registry import register

logger = logging.getLogger(__name__)


@register("huggingface/seq2seq")
class HuggingFaceSeq2SeqTrainer(BaseTrainer):

    @property
    def trainer_type(self) -> str:
        return "huggingface/seq2seq"

    @property
    def task_type(self) -> str:
        return "text2text-generation"

    @property
    def framework(self) -> str:
        return "transformers"

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {
            "base_model": "google/flan-t5-small",
            "epochs": 1,
            "batch_size": 4,
            "learning_rate": 3e-4,
            "input_column": "text",
            "target_column": "label",
            "max_source_length": 256,
            "max_target_length": 32,
        }

    def train(
        self,
        dataset_name: str = "imdb",
        max_samples: int = 500,
        model_name: str = "hf_seq2seq",
        model_version: str = "1.0.0",
        push_to_hub: bool = False,
        hub_repo_id: Optional[str] = None,
        hub_token: Optional[str] = None,
        **kwargs,
    ) -> TrainingResult:
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
            DataCollatorForSeq2Seq,
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
        )

        merged = {**self.default_params(), **kwargs}
        base_model = merged["base_model"]
        in_col = merged["input_column"]
        tgt_col = merged["target_column"]

        logger.info(
            "Fine-tuning seq2seq %s on %s (%d samples)",
            base_model, dataset_name, max_samples,
        )

        eval_samples = max(max_samples // 4, 50)
        train_ds, eval_ds = load_hf_dataset_dict(
            dataset_name, max_samples=max_samples, eval_samples=eval_samples,
        )
        require_columns(train_ds, {"input_column": in_col, "target_column": tgt_col})
        dataset_hash, dataset = dataset_fingerprint(
            {"train": zip([str(x) for x in train_ds[in_col]], [str(x) for x in train_ds[tgt_col]]),
             "test": zip([str(x) for x in eval_ds[in_col]], [str(x) for x in eval_ds[tgt_col]])},
            {"name": dataset_name, "hf_splits": {"train": "train", "test": "test"},
             "seed": DATASET_SEED, "max_samples": max_samples, "eval_samples": eval_samples,
             "columns": {"input": in_col, "target": tgt_col}},
        )

        tokenizer = AutoTokenizer.from_pretrained(base_model)

        def preprocess(batch):
            inputs = [str(x) for x in batch[in_col]]
            targets = [str(x) for x in batch[tgt_col]]
            model_inputs = tokenizer(
                inputs, max_length=merged["max_source_length"],
                truncation=True, padding="max_length",
            )
            labels = tokenizer(
                text_target=targets, max_length=merged["max_target_length"],
                truncation=True, padding="max_length",
            )
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

        train_tok = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
        eval_tok = eval_ds.map(preprocess, batched=True, remove_columns=eval_ds.column_names)

        model = AutoModelForSeq2SeqLM.from_pretrained(base_model)
        out_dir = self.models_dir / f"{model_name}_v{model_version}"

        params: Dict[str, Any] = {
            "base_model": base_model,
            "dataset": dataset_name,
            "max_samples": max_samples,
            "epochs": merged["epochs"],
            "batch_size": merged["batch_size"],
            "learning_rate": merged["learning_rate"],
            "input_column": in_col,
            "target_column": tgt_col,
        }
        params_hash = self._params_hash(params)

        training_args = Seq2SeqTrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=merged["epochs"],
            per_device_train_batch_size=merged["batch_size"],
            per_device_eval_batch_size=merged["batch_size"],
            learning_rate=merged["learning_rate"],
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            logging_steps=50,
            report_to="none",
            predict_with_generate=True,
        )

        collator = DataCollatorForSeq2Seq(tokenizer, model=model)
        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_tok,
            eval_dataset=eval_tok,
            data_collator=collator,
        )
        trainer.train()

        metrics = trainer.evaluate()
        eval_loss = float(metrics.get("eval_loss", 0.0))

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

        logger.info("Seq2seq training complete - eval_loss=%.4f", eval_loss)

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
            metrics={"eval_loss": eval_loss},
            label_map=None,
        )
