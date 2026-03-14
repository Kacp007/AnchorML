"""
Trainer
Trains models via Hugging Face transformers or scikit-learn,
computes all hashes and collects metadata for on-chain registration.
"""

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from hash_calculator import HashCalculator

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    model_path: str
    model_hash: str
    dataset_hash: str
    training_params: Dict[str, Any]
    training_params_hash: str
    accuracy: float
    f1: float
    model_name: str
    model_version: str
    model_type: str


class Trainer:
    """Provides two training backends: scikit-learn and Hugging Face."""

    def __init__(self, models_dir: str = "./models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._hash = HashCalculator()

    # ------------------------------------------------------------------
    # scikit-learn
    # ------------------------------------------------------------------

    def train_sklearn(
        self,
        dataset_name: str = "imdb",
        max_samples: int = 2000,
        max_features: int = 5000,
        C: float = 1.0,
        model_name: str = "sklearn_text_clf",
        model_version: str = "1.0.0",
    ) -> TrainingResult:
        """Train a TF-IDF + Logistic Regression text classifier."""
        logger.info("Loading dataset %s (max %d samples)", dataset_name, max_samples)
        ds = load_dataset(dataset_name, split="train", trust_remote_code=True)
        ds = ds.shuffle(seed=42).select(range(min(max_samples, len(ds))))

        texts = ds["text"]
        labels = ds["label"]

        split = int(len(texts) * 0.8)
        train_texts, test_texts = texts[:split], texts[split:]
        train_labels, test_labels = labels[:split], labels[split:]

        dataset_hash = self._hash.compute_sha256_from_bytes(
            "\n".join(texts).encode("utf-8")
        )

        params = {
            "dataset": dataset_name,
            "max_samples": max_samples,
            "max_features": max_features,
            "C": C,
            "model_type": "LogisticRegression",
        }
        params_hash = self._hash.compute_sha256_from_bytes(
            json.dumps(params, sort_keys=True).encode()
        )

        logger.info("Training scikit-learn pipeline")
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=max_features)),
            ("clf", LogisticRegression(C=C, max_iter=1000)),
        ])
        pipe.fit(train_texts, train_labels)

        preds = pipe.predict(test_texts)
        acc = accuracy_score(test_labels, preds)
        f1 = f1_score(test_labels, preds, average="weighted")

        out_name = f"{model_name}_v{model_version}.joblib"
        out_path = self.models_dir / out_name
        joblib.dump(pipe, out_path)
        model_hash = self._hash.compute_sha256(out_path)

        logger.info("Training complete – accuracy=%.4f  f1=%.4f", acc, f1)

        return TrainingResult(
            model_path=str(out_path),
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            training_params=params,
            training_params_hash=params_hash,
            accuracy=acc,
            f1=f1,
            model_name=model_name,
            model_version=model_version,
            model_type="sklearn/LogisticRegression",
        )

    # ------------------------------------------------------------------
    # Hugging Face transformers
    # ------------------------------------------------------------------

    def train_huggingface(
        self,
        base_model: str = "distilbert-base-uncased",
        dataset_name: str = "imdb",
        max_samples: int = 500,
        epochs: int = 2,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        model_name: str = "hf_text_clf",
        model_version: str = "1.0.0",
    ) -> TrainingResult:
        """Fine-tune a Hugging Face transformer for text classification."""
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer as HFTrainer,
            TrainingArguments,
        )

        logger.info(
            "Fine-tuning %s on %s (%d samples, %d epochs)",
            base_model, dataset_name, max_samples, epochs,
        )

        ds = load_dataset(dataset_name, trust_remote_code=True)
        train_ds = ds["train"].shuffle(seed=42).select(range(min(max_samples, len(ds["train"]))))
        eval_ds = ds["test"].shuffle(seed=42).select(range(min(max_samples // 4, len(ds["test"]))))

        dataset_hash = self._hash.compute_sha256_from_bytes(
            "\n".join(train_ds["text"]).encode("utf-8")
        )

        tokenizer = AutoTokenizer.from_pretrained(base_model)

        def tokenize(batch):
            return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=256)

        train_ds = train_ds.map(tokenize, batched=True)
        eval_ds = eval_ds.map(tokenize, batched=True)
        train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
        eval_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

        model = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=2
        )

        out_dir = self.models_dir / f"{model_name}_v{model_version}"

        params = {
            "base_model": base_model,
            "dataset": dataset_name,
            "max_samples": max_samples,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
        }
        params_hash = self._hash.compute_sha256_from_bytes(
            json.dumps(params, sort_keys=True).encode()
        )

        training_args = TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            eval_strategy="epoch",
            save_strategy="epoch",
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
        acc = metrics.get("eval_accuracy", 0.0)
        f1_val = metrics.get("eval_f1", 0.0)

        trainer.save_model(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))

        model_hash = self._hash_directory(out_dir)

        logger.info("HF training complete – accuracy=%.4f  f1=%.4f", acc, f1_val)

        return TrainingResult(
            model_path=str(out_dir),
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            training_params=params,
            training_params_hash=params_hash,
            accuracy=acc,
            f1=f1_val,
            model_name=model_name,
            model_version=model_version,
            model_type=f"transformers/{base_model}",
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _hash_directory(self, directory: Path) -> str:
        """Compute a single SHA-256 over all files in a directory (sorted)."""
        import hashlib

        h = hashlib.sha256()
        for p in sorted(directory.rglob("*")):
            if p.is_file():
                with open(p, "rb") as f:
                    for block in iter(lambda: f.read(4096), b""):
                        h.update(block)
        return h.hexdigest()
