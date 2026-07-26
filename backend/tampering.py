"""
Tampering Simulator
Demonstrates that blockchain-stored hashes detect model file manipulation.
All attacks operate on a **copy** of the model file -- the original is never modified.

Supports both linear models (LogReg, SVM -- coef_/intercept_) and
tree-based models (Random Forest, Gradient Boosting -- tree structure).
"""

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np

from core.hashing import sha256_file

logger = logging.getLogger(__name__)


@dataclass
class TamperingResult:
    attack_name: str
    attack_description: str
    original_hash: str
    tampered_hash: str
    tampered_path: str
    accuracy_before: Optional[float] = None
    accuracy_after: Optional[float] = None


class TamperingSimulator:
    """Simulates common model-tampering attacks and shows hash divergence."""

    # ------------------------------------------------------------------
    # Attack: weight / parameter poisoning
    # ------------------------------------------------------------------

    def poison_weights(self, model_path: str) -> TamperingResult:
        """Perturb ~10 % of classifier parameters (works for any sklearn model)."""
        src = Path(model_path)
        original_hash = sha256_file(src)

        pipe = joblib.load(src)
        clf = self._get_classifier(pipe)
        rng = np.random.default_rng(42)

        if self._is_linear(clf):
            desc = self._poison_linear(clf, rng)
        elif self._is_tree_ensemble(clf):
            desc = self._poison_tree_ensemble(clf, rng)
        else:
            desc = self._poison_generic(clf, rng)

        tampered_path = self._save_temp(pipe, src.suffix)
        tampered_hash = sha256_file(tampered_path)

        return TamperingResult(
            attack_name="Weight poisoning",
            attack_description=desc,
            original_hash=original_hash,
            tampered_hash=tampered_hash,
            tampered_path=tampered_path,
        )

    # ------------------------------------------------------------------
    # Attack: backdoor injection
    # ------------------------------------------------------------------

    def inject_backdoor(self, model_path: str) -> TamperingResult:
        """Shift decision boundary so the model always favours one class."""
        src = Path(model_path)
        original_hash = sha256_file(src)

        pipe = joblib.load(src)
        clf = self._get_classifier(pipe)

        if self._is_linear(clf):
            desc = self._backdoor_linear(clf)
        elif self._is_tree_ensemble(clf):
            desc = self._backdoor_tree_ensemble(clf)
        else:
            desc = self._backdoor_generic(clf)

        tampered_path = self._save_temp(pipe, src.suffix)
        tampered_hash = sha256_file(tampered_path)

        return TamperingResult(
            attack_name="Backdoor injection",
            attack_description=desc,
            original_hash=original_hash,
            tampered_hash=tampered_hash,
            tampered_path=tampered_path,
        )

    # ------------------------------------------------------------------
    # Attack: bit-flip (model-agnostic)
    # ------------------------------------------------------------------

    def flip_bits(self, model_path: str) -> TamperingResult:
        """Randomly flip bytes in the raw binary file."""
        src = Path(model_path)
        original_hash = sha256_file(src)

        data = src.read_bytes()
        ba = bytearray(data)

        rng = np.random.default_rng(42)
        n_flip = max(1, len(ba) // 1000)
        positions = rng.choice(len(ba), size=n_flip, replace=False)
        for pos in positions:
            ba[pos] ^= 0xFF

        fd, tmp = tempfile.mkstemp(suffix=src.suffix)
        os.close(fd)
        Path(tmp).write_bytes(bytes(ba))

        tampered_hash = sha256_file(tmp)

        return TamperingResult(
            attack_name="Bit-flip (binary corruption)",
            attack_description=(
                f"Flipped {n_flip} bytes in the raw model file "
                f"({len(ba):,} bytes total). Simulates file-level "
                f"corruption or intentional binary patching."
            ),
            original_hash=original_hash,
            tampered_hash=tampered_hash,
            tampered_path=tmp,
        )

    # ------------------------------------------------------------------
    # Evaluation helper
    # ------------------------------------------------------------------

    def evaluate_sklearn(self, model_path: str, n_samples: int = 200, dataset: str = "imdb"):
        """Quick accuracy check on a small slice of the model's training dataset."""
        from datasets import load_dataset
        from sklearn.metrics import accuracy_score

        pipe = joblib.load(model_path)
        ds = load_dataset(dataset, split="test")
        ds = ds.shuffle(seed=0).select(range(min(n_samples, len(ds))))
        preds = pipe.predict(ds["text"])
        return accuracy_score(ds["label"], preds)

    # ------------------------------------------------------------------
    # Query supported attacks for a given model
    # ------------------------------------------------------------------

    def supported_attacks(self, model_path: str) -> List[str]:
        """Return attack names that are applicable to the given model file.

        Bit-flip works on any file. Weight poisoning / backdoor injection need a
        classifier exposing mutable numeric attributes (linear, tree ensemble,
        or the generic fallback); they are only offered when one is detected.
        """
        attacks = ["Bit-flip (binary corruption)"]
        try:
            pipe = joblib.load(model_path)
            clf = self._get_classifier(pipe)
            mutable = (
                self._is_linear(clf)
                or self._is_tree_ensemble(clf)
                or any(hasattr(clf, a) for a in (
                    "feature_importances_", "class_prior_", "class_log_prior_", "intercept_",
                ))
            )
            if mutable:
                attacks = ["Weight poisoning", "Backdoor injection"] + attacks
        except Exception:
            pass
        return attacks

    # ==================================================================
    # Linear-model helpers (LogReg, LinearSVC, …)
    # ==================================================================

    @staticmethod
    def _is_linear(clf) -> bool:
        return hasattr(clf, "coef_") and hasattr(clf, "intercept_")

    @staticmethod
    def _poison_linear(clf, rng) -> str:
        coef = clf.coef_.copy()
        n_flip = max(1, int(coef.size * 0.1))
        indices = rng.choice(coef.size, size=n_flip, replace=False)
        coef.flat[indices] *= -1
        clf.coef_ = coef
        return (
            f"Flipped the sign of {n_flip} out of {clf.coef_.size} "
            f"classifier coefficients (~10 %). This silently degrades "
            f"prediction quality without changing the model structure."
        )

    @staticmethod
    def _backdoor_linear(clf) -> str:
        clf.intercept_ = clf.intercept_ + 50.0
        return (
            "Added a large bias (+50) to the classifier intercept. "
            "The model now almost always predicts the same class, "
            "regardless of input."
        )

    # ==================================================================
    # Tree-ensemble helpers (RandomForest, GradientBoosting, …)
    # ==================================================================

    @staticmethod
    def _is_tree_ensemble(clf) -> bool:
        return hasattr(clf, "estimators_") and hasattr(clf, "n_estimators")

    @staticmethod
    def _poison_tree_ensemble(clf, rng) -> str:
        n_trees = len(clf.estimators_)
        n_perturbed = max(1, n_trees // 5)
        chosen = rng.choice(n_trees, size=n_perturbed, replace=False)
        total_nodes = 0
        for idx in chosen:
            tree = clf.estimators_[idx]
            t = tree.tree_ if hasattr(tree, "tree_") else tree
            thresholds = t.threshold.copy()
            mask = thresholds != -2.0  # -2 marks leaves
            n_internal = int(mask.sum())
            if n_internal > 0:
                flip_count = max(1, n_internal // 5)
                internal_idx = np.where(mask)[0]
                to_flip = rng.choice(internal_idx, size=min(flip_count, len(internal_idx)), replace=False)
                thresholds[to_flip] += rng.normal(0, 0.5, size=len(to_flip))
                t.threshold[:] = thresholds
                total_nodes += len(to_flip)
        return (
            f"Perturbed split thresholds in {n_perturbed} out of {n_trees} "
            f"trees ({total_nodes} internal nodes altered). This subtly "
            f"shifts decision boundaries without changing tree structure."
        )

    @staticmethod
    def _backdoor_tree_ensemble(clf) -> str:
        n_trees = len(clf.estimators_)
        for est in clf.estimators_:
            tree = est.tree_ if hasattr(est, "tree_") else est
            leaves = tree.threshold == -2.0
            tree.value[leaves] = 0.0
            if tree.value.ndim == 3:
                tree.value[leaves, 0, 0] = 1000.0
            else:
                tree.value[leaves, 0] = 1000.0
        return (
            f"Forced all {n_trees} trees to output class 0 by "
            f"overwriting leaf values. The model now almost always "
            f"predicts the same class, regardless of input."
        )

    # ==================================================================
    # Generic fallback (works on any sklearn estimator with attributes)
    # ==================================================================

    @staticmethod
    def _poison_generic(clf, rng) -> str:
        for attr in ("feature_importances_", "class_prior_", "class_log_prior_"):
            if hasattr(clf, attr):
                arr = getattr(clf, attr).copy()
                n_flip = max(1, int(arr.size * 0.1))
                indices = rng.choice(arr.size, size=n_flip, replace=False)
                arr.flat[indices] *= -1
                setattr(clf, attr, arr)
                return (
                    f"Flipped the sign of {n_flip} values in {attr}. "
                    f"This degrades prediction quality."
                )
        return "No mutable numeric attribute found; model may be resilient to this attack."

    @staticmethod
    def _backdoor_generic(clf) -> str:
        for attr in ("intercept_", "class_prior_", "class_log_prior_"):
            if hasattr(clf, attr):
                arr = getattr(clf, attr)
                setattr(clf, attr, arr + 50.0)
                return (
                    f"Added a large bias (+50) to {attr}. "
                    f"The model now almost always predicts one class."
                )
        return "No suitable attribute found for backdoor injection."

    # ==================================================================
    # Shared helpers
    # ==================================================================

    @staticmethod
    def _get_classifier(pipe):
        """Extract the classifier step from an sklearn Pipeline."""
        if hasattr(pipe, "named_steps"):
            for name in ("clf", "classifier", "lr", "svc"):
                if name in pipe.named_steps:
                    return pipe.named_steps[name]
            return list(pipe.named_steps.values())[-1]
        return pipe

    @staticmethod
    def _save_temp(obj, suffix: str) -> str:
        fd, path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        joblib.dump(obj, path)
        return path
