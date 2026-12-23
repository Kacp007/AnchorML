"""HuggingFace transformer fine-tuning adapter (text classification)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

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


@register("huggingface")
class HuggingFaceTrainer(BaseTrainer):

    @property
    def trainer_type(self) -> str:
        return "huggingface"

    @property
    def task_type(self) -> str:
        return "text-classification"

    @property
    def framework(self) -> str:
        return "transformers"

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {
            "base_model": "distilbert-base-uncased",
            "epochs": 2,
            "batch_size": 8,
            "learning_rate": 2e-5,
            "text_column": "text",
            "label_column": "label",
        }

    def train(
        self,
        dataset_name: str = "imdb",
        max_samples: int = 500,
        model_name: str = "hf_text_clf",
        model_version: str = "1.0.0",
        push_to_hub: bool = False,
        hub_repo_id: Optional[str] = None,
        hub_token: Optional[str] = None,
        **kwargs,
    ) -> TrainingResult:
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer as HFTrainer,
            TrainingArguments,
        )

        merged = {**self.default_params(), **kwargs}
        base_model = merged["base_model"]
        epochs = merged["epochs"]
        batch_size = merged["batch_size"]
        learning_rate = merged["learning_rate"]
        text_col = merged["text_column"]
        label_col = merged["label_column"]

        logger.info(
            "Fine-tuning %s on %s (%d samples, %d epochs)",
            base_model, dataset_name, max_samples, epochs,
        )

        eval_samples = max(max_samples // 4, 50)
        train_ds, eval_ds = load_hf_dataset_dict(
            dataset_name, max_samples=max_samples, eval_samples=eval_samples,
        )

        require_columns(train_ds, {"text_column": text_col, "label_column": label_col})
        # The Trainer looks for a column literally named "label".
        if label_col != "label":
            train_ds = train_ds.rename_column(label_col, "label")
            eval_ds = eval_ds.rename_column(label_col, "label")

        dataset_hash, dataset = dataset_fingerprint(
            {"train": zip([str(x) for x in train_ds[text_col]], train_ds["label"]),
             "test": zip([str(x) for x in eval_ds[text_col]], eval_ds["label"])},
            {"name": dataset_name, "hf_splits": {"train": "train", "test": "test"},
             "seed": DATASET_SEED, "max_samples": max_samples, "eval_samples": eval_samples,
             "columns": {"text": text_col, "label": label_col}},
        )

        num_labels = len(set(train_ds["label"]))
        label_map = self._build_label_map(train_ds["label"])

        tokenizer = AutoTokenizer.from_pretrained(base_model)

        def tokenize(batch):
            return tokenizer(
                [str(x) for x in batch[text_col]],
                padding="max_length", truncation=True, max_length=256,
            )

        train_ds = train_ds.map(tokenize, batched=True)
        eval_ds = eval_ds.map(tokenize, batched=True)
        train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
        eval_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

        model = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=num_labels,
        )

        out_dir = self.models_dir / f"{model_name}_v{model_version}"

        params: Dict[str, Any] = {
            "base_model": base_model,
            "dataset": dataset_name,
            "max_samples": max_samples,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "num_labels": num_labels,
            "text_column": text_col,
            "label_column": label_col,
        }
        params_hash = self._params_hash(params)

        training_args = TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            logging_steps=50,
            report_to="none",
        )

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return {
                "accuracy": accuracy_score(labels, preds),
                "f1": f1_score(labels, preds, average="weighted"),
            }

        trainer = HFTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            compute_metrics=compute_metrics,
        )
        trainer.train()

        metrics = trainer.evaluate()
        acc = float(metrics.get("eval_accuracy", 0.0))
        f1_val = float(metrics.get("eval_f1", 0.0))

        trainer.save_model(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))

        meta = {"label_map": label_map, "trainer_type": self.trainer_type, "num_labels": num_labels}
        self._save_metadata(out_dir / "training_meta.json", meta)

        discard_trainer_checkpoints(out_dir)
        model_hash = self._hash_directory(out_dir)

        artifact_uri = maybe_push(
            out_dir, push_to_hub, hub_repo_id, hub_token, fallback_uri=str(out_dir)
        )

        logger.info("HF training complete - accuracy=%.4f  f1=%.4f", acc, f1_val)

        return TrainingResult(
            model_path=str(out_dir),
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            dataset=dataset,
            training_params=params,
            training_params_hash=params_hash,
            accuracy=acc,
            f1=f1_val,
            model_name=model_name,
            model_version=model_version,
            model_type=f"transformers/{base_model}",
            task_type=self.task_type,
            framework=self.framework,
            base_model=base_model,
            artifact_uri=artifact_uri,
            metrics={"accuracy": acc, "f1": f1_val},
            label_map=label_map,
        )
