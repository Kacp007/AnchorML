"""
sklearn text-classification adapter.

A single class handles every supported sklearn classifier; the estimators are
described declaratively in ``_ESTIMATORS`` and registered under one key each
(``sklearn/LogisticRegression`` etc.).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict

import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from anchor_ml.training.base import BaseTrainer, TrainingResult
from anchor_ml.training.data import (
    DATASET_SEED,
    TRAIN_RATIO,
    dataset_fingerprint,
    load_hf_dataset,
    require_columns,
    train_test_split,
)
from anchor_ml.training.registry import register

logger = logging.getLogger(__name__)


# Each entry: estimator factory (built from merged params) + default params.
_ESTIMATORS: Dict[str, Dict[str, Any]] = {
    "LogisticRegression": {
        "factory": lambda p: LogisticRegression(C=p.get("C", 1.0), max_iter=1000),
        "defaults": {"max_features": 5000, "C": 1.0},
    },
    "NaiveBayes": {
        "factory": lambda p: MultinomialNB(alpha=p.get("alpha", 1.0)),
        "defaults": {"max_features": 5000, "alpha": 1.0},
    },
    "SVM": {
        "factory": lambda p: LinearSVC(C=p.get("C", 1.0), max_iter=2000),
        "defaults": {"max_features": 5000, "C": 1.0},
    },
    "RandomForest": {
        "factory": lambda p: RandomForestClassifier(
            n_estimators=p.get("n_estimators", 100), n_jobs=-1, random_state=42
        ),
        "defaults": {"max_features": 5000, "n_estimators": 100},
    },
    "GradientBoosting": {
        "factory": lambda p: GradientBoostingClassifier(
            n_estimators=p.get("n_estimators", 100),
            learning_rate=p.get("learning_rate", 0.1),
            random_state=42,
        ),
        "defaults": {"max_features": 5000, "n_estimators": 100, "learning_rate": 0.1},
    },
}


class SklearnTextClassifier(BaseTrainer):
    """TF-IDF + a configurable sklearn classifier.

    Concrete estimator is selected via the ``_estimator_name`` class attribute
    set when the adapter is registered.
    """

    _estimator_name: str = "LogisticRegression"

    @property
    def _spec(self) -> Dict[str, Any]:
        return _ESTIMATORS[self._estimator_name]

    @property
    def trainer_type(self) -> str:
        return f"sklearn/{self._estimator_name}"

    @property
    def task_type(self) -> str:
        return "text-classification"

    @property
    def framework(self) -> str:
        return "sklearn"

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {
            **_ESTIMATORS[cls._estimator_name]["defaults"],
            "text_column": "text",
            "label_column": "label",
        }

    def _build_pipeline(self, **params) -> Pipeline:
        factory: Callable = self._spec["factory"]
        return Pipeline([
            ("tfidf", TfidfVectorizer(max_features=params.get("max_features", 5000))),
            ("clf", factory(params)),
        ])

    def train(
        self,
        dataset_name: str = "imdb",
        max_samples: int = 2000,
        model_name: str = "text_clf",
        model_version: str = "1.0.0",
        **kwargs,
    ) -> TrainingResult:
        merged = {**self.default_params(), **kwargs}
        text_col = merged["text_column"]
        label_col = merged["label_column"]

        logger.info("Loading dataset %s (max %d samples)", dataset_name, max_samples)
        ds = load_hf_dataset(dataset_name, split="train", max_samples=max_samples)
        require_columns(ds, {"text_column": text_col, "label_column": label_col})
        texts = [str(x) for x in ds[text_col]]
        labels = ds[label_col]
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            texts, labels
        )
        dataset_hash, dataset = dataset_fingerprint(
            {"train": zip(train_texts, train_labels), "test": zip(test_texts, test_labels)},
            {"name": dataset_name, "hf_split": "train", "seed": DATASET_SEED,
             "max_samples": max_samples, "train_ratio": TRAIN_RATIO,
             "columns": {"text": text_col, "label": label_col}},
        )
        label_map = self._build_label_map(labels)

        params = {
            "dataset": dataset_name,
            "max_samples": max_samples,
            "model_type": self.trainer_type,
            **merged,
        }
        params_hash = self._params_hash(params)

        logger.info("Training %s pipeline", self.trainer_type)
        pipe = self._build_pipeline(**merged)
        pipe.fit(train_texts, train_labels)

        preds = pipe.predict(test_texts)
        acc = float(accuracy_score(test_labels, preds))
        f1_val = float(f1_score(test_labels, preds, average="weighted"))

        out_path = self.models_dir / f"{model_name}_v{model_version}.joblib"
        joblib.dump(pipe, out_path)
        model_hash = self._artifact_hash(out_path)

        meta_path = self.models_dir / f"{model_name}_v{model_version}.meta.json"
        self._save_metadata(
            meta_path, {"label_map": label_map, "trainer_type": self.trainer_type}
        )

        logger.info("Training complete - accuracy=%.4f  f1=%.4f", acc, f1_val)

        return TrainingResult(
            model_path=str(out_path),
            model_hash=model_hash,
            dataset_hash=dataset_hash,
            dataset=dataset,
            training_params=params,
            training_params_hash=params_hash,
            accuracy=acc,
            f1=f1_val,
            model_name=model_name,
            model_version=model_version,
            model_type=self.trainer_type,
            task_type=self.task_type,
            framework=self.framework,
            base_model="tfidf",
            artifact_uri=str(out_path),
            metrics={"accuracy": acc, "f1": f1_val},
            label_map=label_map,
        )


def _make_adapter(name: str) -> type:
    """Create a thin registered subclass bound to one estimator name."""
    cls = type(
        f"{name}TextClassifier",
        (SklearnTextClassifier,),
        {"_estimator_name": name, "__doc__": f"TF-IDF + {name}."},
    )
    return cls


for _name in _ESTIMATORS:
    register(f"sklearn/{_name}")(_make_adapter(_name))
