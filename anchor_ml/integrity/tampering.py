"""
Tampering simulator: shows that on-chain hashes detect a modified model file.
Every attack edits a **copy**; the original is never modified.

Weight poisoning and backdoor injection edit sklearn models (linear models
through ``coef_``/``intercept_``, tree ensembles through their trees, other
estimators through a generic fallback); bit-flip works on any file.
"""

import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np

from anchor_ml.core.hashing import sha256_file

logger = logging.getLogger(__name__)

# How many individual before/after values an attack reports for display.
_SAMPLE_LIMIT = 8


@dataclass
class ValueChange:
    """A single value the attack rewrote, captured before and after."""

    location: str
    before: str
    after: str


@dataclass
class Mutation:
    """What an attack did to the deserialised model, in reportable form."""

    description: str
    target: str
    changed: int
    total: int
    samples: List[ValueChange] = field(default_factory=list)


@dataclass
class TamperingResult:
    attack_name: str
    attack_description: str
    original_hash: str
    tampered_hash: str
    tampered_path: str
    accuracy_before: Optional[float] = None
    accuracy_after: Optional[float] = None
    # Explanatory detail for the UI: which object was edited, how much of it
    # changed, and concrete before/after values.
    target: str = ""
    changed: int = 0
    total: int = 0
    samples: List[ValueChange] = field(default_factory=list)
    original_size: int = 0
    tampered_size: int = 0
    steps: List["TamperingStep"] = field(default_factory=list)


@dataclass
class TamperingStep:
    """One stage of the attack-and-detect pipeline, with its real values."""

    title: str
    detail: str


class TamperingSimulator:
    """Simulates common model-tampering attacks and shows hash divergence."""

    # ------------------------------------------------------------------
    # Attack: weight / parameter poisoning
    # ------------------------------------------------------------------

    def poison_weights(self, model_path: str) -> TamperingResult:
        """Perturb ~10 % of classifier parameters (works for any sklearn model)."""
        src = Path(model_path)
        original_hash = sha256_file(src)
        original_size = src.stat().st_size

        pipe = joblib.load(src)
        clf = self._get_classifier(pipe)
        rng = np.random.default_rng(42)

        if self._is_linear(clf):
            mutation = self._poison_linear(clf, rng)
        elif self._is_tree_ensemble(clf):
            mutation = self._poison_tree_ensemble(clf, rng)
        else:
            mutation = self._poison_generic(clf, rng)

        tampered_path = self._save_temp(pipe, src.suffix)
        tampered_hash = sha256_file(tampered_path)

        return self._build_result(
            attack_name="Weight poisoning",
            mutation=mutation,
            src=src,
            classifier=type(clf).__name__,
            original_hash=original_hash,
            original_size=original_size,
            tampered_path=tampered_path,
            tampered_hash=tampered_hash,
        )

    # ------------------------------------------------------------------
    # Attack: backdoor injection
    # ------------------------------------------------------------------

    def inject_backdoor(self, model_path: str) -> TamperingResult:
        """Shift decision boundary so the model always favours one class."""
        src = Path(model_path)
        original_hash = sha256_file(src)
        original_size = src.stat().st_size

        pipe = joblib.load(src)
        clf = self._get_classifier(pipe)

        if self._is_linear(clf):
            mutation = self._backdoor_linear(clf)
        elif self._is_tree_ensemble(clf):
            mutation = self._backdoor_tree_ensemble(clf)
        else:
            mutation = self._backdoor_generic(clf)

        tampered_path = self._save_temp(pipe, src.suffix)
        tampered_hash = sha256_file(tampered_path)

        return self._build_result(
            attack_name="Backdoor injection",
            mutation=mutation,
            src=src,
            classifier=type(clf).__name__,
            original_hash=original_hash,
            original_size=original_size,
            tampered_path=tampered_path,
            tampered_hash=tampered_hash,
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
        samples = []
        for pos in positions:
            offset = int(pos)
            before = ba[offset]
            ba[offset] ^= 0xFF
            if len(samples) < _SAMPLE_LIMIT:
                samples.append(ValueChange(
                    location=f"byte 0x{offset:08x}",
                    before=f"0x{before:02x} ({before:08b})",
                    after=f"0x{ba[offset]:02x} ({ba[offset]:08b})",
                ))
        samples.sort(key=lambda change: change.location)

        fd, tmp = tempfile.mkstemp(suffix=src.suffix)
        os.close(fd)
        Path(tmp).write_bytes(bytes(ba))

        tampered_hash = sha256_file(tmp)
        description = (
            f"Inverted every bit of {n_flip} bytes chosen at random from the "
            f"{len(ba):,}-byte file. Simulates file-level corruption or a "
            f"binary patch applied without touching the training pipeline."
        )

        return TamperingResult(
            attack_name="Bit-flip (binary corruption)",
            attack_description=description,
            original_hash=original_hash,
            tampered_hash=tampered_hash,
            tampered_path=tmp,
            target="raw bytes on disk",
            changed=n_flip,
            total=len(ba),
            samples=samples,
            original_size=len(ba),
            tampered_size=len(ba),
            steps=[
                TamperingStep(
                    "Read the registered artifact",
                    f"{src.name} — {len(ba):,} bytes, "
                    f"SHA-256 {original_hash}",
                ),
                TamperingStep(
                    "Copy the raw bytes to a scratch file",
                    f"The registered file is never modified; the attack works "
                    f"on {Path(tmp).name}.",
                ),
                TamperingStep(
                    "Flip bits without deserialising the model",
                    f"XOR 0xFF over {n_flip} byte(s) at random offsets "
                    f"({n_flip / len(ba):.3%} of the file). No sklearn object "
                    f"is ever loaded, so this also works on formats we cannot "
                    f"parse.",
                ),
                TamperingStep(
                    "Write the tampered file",
                    f"{len(ba):,} bytes — the size is unchanged, so a "
                    f"file-listing check would notice nothing.",
                ),
                TamperingStep(
                    "Recompute SHA-256 over the tampered file",
                    tampered_hash,
                ),
            ],
        )

    # ------------------------------------------------------------------
    # Result assembly
    # ------------------------------------------------------------------

    def _build_result(
        self,
        *,
        attack_name: str,
        mutation: Mutation,
        src: Path,
        classifier: str,
        original_hash: str,
        original_size: int,
        tampered_path: str,
        tampered_hash: str,
    ) -> TamperingResult:
        """Turn a mutation into a result carrying the full, narratable flow."""
        tampered_size = Path(tampered_path).stat().st_size
        share = f" ({mutation.changed / mutation.total:.1%} of them)" if mutation.total else ""
        return TamperingResult(
            attack_name=attack_name,
            attack_description=mutation.description,
            original_hash=original_hash,
            tampered_hash=tampered_hash,
            tampered_path=tampered_path,
            target=mutation.target,
            changed=mutation.changed,
            total=mutation.total,
            samples=mutation.samples,
            original_size=original_size,
            tampered_size=tampered_size,
            steps=[
                TamperingStep(
                    "Read the registered artifact",
                    f"{src.name} — {original_size:,} bytes, "
                    f"SHA-256 {original_hash}",
                ),
                TamperingStep(
                    "Deserialise it in memory",
                    f"Loaded the pipeline and selected its classifier step "
                    f"({classifier}). The registered file on disk is never "
                    f"modified.",
                ),
                TamperingStep(
                    "Locate the values to rewrite",
                    f"Target: {mutation.target} — {mutation.total:,} value(s) "
                    f"available.",
                ),
                TamperingStep(
                    "Rewrite them",
                    f"{mutation.changed:,} value(s) changed{share}. "
                    f"{mutation.description}",
                ),
                TamperingStep(
                    "Re-serialise to a scratch file",
                    f"{Path(tampered_path).name} — {tampered_size:,} bytes "
                    f"({tampered_size - original_size:+,} vs the original).",
                ),
                TamperingStep(
                    "Recompute SHA-256 over the tampered file",
                    tampered_hash,
                ),
            ],
        )

    # ------------------------------------------------------------------
    # Evaluation helper
    # ------------------------------------------------------------------

    def evaluate_sklearn(
        self,
        model_path: str,
        n_samples: int = 200,
        dataset: str = "imdb",
        text_column: str = "text",
        label_column: str = "label",
    ):
        """Quick accuracy check on a small slice of the model's training dataset."""
        from datasets import load_dataset
        from sklearn.metrics import accuracy_score

        pipe = joblib.load(model_path)
        ds = load_dataset(dataset, split="test")
        ds = ds.shuffle(seed=0).select(range(min(n_samples, len(ds))))
        preds = pipe.predict([str(x) for x in ds[text_column]])
        return accuracy_score(ds[label_column], preds)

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
                    "feature_log_prob_", "feature_importances_",
                    "class_prior_", "class_log_prior_", "intercept_",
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
    def _poison_linear(clf, rng) -> Mutation:
        coef = clf.coef_.copy()
        n_flip = max(1, int(coef.size * 0.1))
        indices = rng.choice(coef.size, size=n_flip, replace=False)
        samples = [
            ValueChange(
                location=f"coef_{list(np.unravel_index(int(i), coef.shape))}",
                before=f"{float(coef.flat[int(i)]):+.6f}",
                after=f"{-float(coef.flat[int(i)]):+.6f}",
            )
            for i in sorted(indices)[:_SAMPLE_LIMIT]
        ]
        coef.flat[indices] *= -1
        clf.coef_ = coef
        return Mutation(
            description=(
                "Each selected coefficient keeps its magnitude but has its sign "
                "inverted, so the word it represents now argues for the opposite "
                "class. Structure and file layout stay intact."
            ),
            target=f"{type(clf).__name__}.coef_ {tuple(coef.shape)}",
            changed=n_flip,
            total=int(coef.size),
            samples=samples,
        )

    @staticmethod
    def _backdoor_linear(clf) -> Mutation:
        before = np.atleast_1d(clf.intercept_).astype(float).copy()
        clf.intercept_ = clf.intercept_ + 50.0
        after = np.atleast_1d(clf.intercept_).astype(float)
        samples = [
            ValueChange(
                location=f"intercept_[{i}]",
                before=f"{before[i]:+.6f}",
                after=f"{after[i]:+.6f}",
            )
            for i in range(min(len(before), _SAMPLE_LIMIT))
        ]
        return Mutation(
            description=(
                "A +50 bias overwhelms every coefficient contribution, so the "
                "decision function stays on one side of zero no matter what the "
                "input says. Only a handful of numbers change."
            ),
            target=f"{type(clf).__name__}.intercept_",
            changed=int(before.size),
            total=int(before.size),
            samples=samples,
        )

    # ==================================================================
    # Tree-ensemble helpers (RandomForest, GradientBoosting, …)
    # ==================================================================

    @staticmethod
    def _is_tree_ensemble(clf) -> bool:
        return hasattr(clf, "estimators_") and hasattr(clf, "n_estimators")

    @staticmethod
    def _poison_tree_ensemble(clf, rng) -> Mutation:
        trees = list(np.ravel(clf.estimators_))
        n_trees = len(trees)
        n_perturbed = max(1, n_trees // 5)
        chosen = rng.choice(n_trees, size=n_perturbed, replace=False)
        total_nodes = 0
        total_internal = 0
        samples: List[ValueChange] = []
        for idx in chosen:
            est = trees[int(idx)]
            t = est.tree_ if hasattr(est, "tree_") else est
            thresholds = t.threshold.copy()
            mask = thresholds != -2.0  # -2 marks leaves
            n_internal = int(mask.sum())
            total_internal += n_internal
            if n_internal > 0:
                flip_count = max(1, n_internal // 5)
                internal_idx = np.where(mask)[0]
                to_flip = rng.choice(
                    internal_idx, size=min(flip_count, len(internal_idx)), replace=False
                )
                noise = rng.normal(0, 0.5, size=len(to_flip))
                for node, delta in zip(to_flip, noise):
                    if len(samples) < _SAMPLE_LIMIT:
                        samples.append(ValueChange(
                            location=f"tree[{int(idx)}].threshold[{int(node)}]",
                            before=f"{float(thresholds[node]):+.6f}",
                            after=f"{float(thresholds[node] + delta):+.6f}",
                        ))
                thresholds[to_flip] += noise
                t.threshold[:] = thresholds
                total_nodes += len(to_flip)
        return Mutation(
            description=(
                f"Nudged split thresholds in {n_perturbed} of {n_trees} trees. "
                "Every tree keeps its shape, so the model still looks normal; "
                "only the numbers it compares against moved."
            ),
            target=f"{type(clf).__name__} split thresholds",
            changed=total_nodes,
            total=total_internal,
            samples=samples,
        )

    @staticmethod
    def _backdoor_tree_ensemble(clf) -> Mutation:
        trees = list(np.ravel(clf.estimators_))
        n_trees = len(trees)
        total_leaves = 0
        samples: List[ValueChange] = []
        for tree_index, est in enumerate(trees):
            tree = est.tree_ if hasattr(est, "tree_") else est
            leaves = tree.threshold == -2.0
            leaf_indices = np.where(leaves)[0]
            total_leaves += len(leaf_indices)
            for node in leaf_indices[:1]:
                if len(samples) < _SAMPLE_LIMIT:
                    before = np.ravel(tree.value[int(node)])
                    samples.append(ValueChange(
                        location=f"tree[{tree_index}].value[{int(node)}]",
                        before=np.array2string(before, precision=4, separator=", "),
                        after="[1000.0, 0.0, …]",
                    ))
            tree.value[leaves] = 0.0
            if tree.value.ndim == 3:
                tree.value[leaves, 0, 0] = 1000.0
            else:
                tree.value[leaves, 0] = 1000.0
        return Mutation(
            description=(
                f"Every leaf in all {n_trees} trees now votes for class 0 with "
                "overwhelming weight, so the ensemble returns the same answer "
                "for any input while its structure is untouched."
            ),
            target=f"{type(clf).__name__} leaf values",
            changed=total_leaves,
            total=total_leaves,
            samples=samples,
        )

    # ==================================================================
    # Generic fallback (works on any sklearn estimator with attributes)
    # ==================================================================

    @staticmethod
    def _poison_generic(clf, rng) -> Mutation:
        # Ordered most- to least-informative: the first attribute a model
        # exposes is the one that actually carries its learned weights.
        for attr in (
            "feature_log_prob_",
            "feature_importances_",
            "class_prior_",
            "class_log_prior_",
        ):
            if hasattr(clf, attr):
                arr = getattr(clf, attr).copy()
                n_flip = max(1, int(arr.size * 0.1))
                indices = rng.choice(arr.size, size=n_flip, replace=False)
                samples = [
                    ValueChange(
                        location=f"{attr}[{int(i)}]",
                        before=f"{float(arr.flat[int(i)]):+.6f}",
                        after=f"{-float(arr.flat[int(i)]):+.6f}",
                    )
                    for i in sorted(indices)[:_SAMPLE_LIMIT]
                ]
                arr.flat[indices] *= -1
                setattr(clf, attr, arr)
                return Mutation(
                    description=(
                        f"Inverted the sign of selected {attr} values, so the "
                        "evidence they encode now points the wrong way."
                    ),
                    target=f"{type(clf).__name__}.{attr}",
                    changed=n_flip,
                    total=int(arr.size),
                    samples=samples,
                )
        return Mutation(
            description=(
                "No mutable numeric attribute was found on this estimator, so "
                "nothing was changed."
            ),
            target=type(clf).__name__,
            changed=0,
            total=0,
        )

    @staticmethod
    def _backdoor_generic(clf) -> Mutation:
        for attr in ("intercept_", "class_prior_", "class_log_prior_"):
            if hasattr(clf, attr):
                before = np.atleast_1d(getattr(clf, attr)).astype(float).copy()
                setattr(clf, attr, getattr(clf, attr) + 50.0)
                after = np.atleast_1d(getattr(clf, attr)).astype(float)
                samples = [
                    ValueChange(
                        location=f"{attr}[{i}]",
                        before=f"{before[i]:+.6f}",
                        after=f"{after[i]:+.6f}",
                    )
                    for i in range(min(len(before), _SAMPLE_LIMIT))
                ]
                return Mutation(
                    description=(
                        f"A +50 bias on {attr} dominates every other term, "
                        "pinning the prediction to one class."
                    ),
                    target=f"{type(clf).__name__}.{attr}",
                    changed=int(before.size),
                    total=int(before.size),
                    samples=samples,
                )
        return Mutation(
            description=(
                "No attribute suitable for a backdoor was found, so nothing "
                "was changed."
            ),
            target=type(clf).__name__,
            changed=0,
            total=0,
        )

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
