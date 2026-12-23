"""
Versioned provenance schema (dataclasses, no external dependency).

A ``ModelProvenance`` instance is the full off-chain record for a trained
model. Its canonical-JSON hash is what gets anchored on-chain.
"""

from __future__ import annotations

import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

SCHEMA_VERSION = "1"


@dataclass
class EnvironmentInfo:
    """Software + hardware context captured at training time."""

    python: str = ""
    platform: str = ""
    cpu: str = ""
    cpu_cores: int = 0
    ram_gb: float = 0.0
    gpu: str = ""
    gpu_vram_gb: float = 0.0
    torch: str = ""
    transformers: str = ""
    sklearn: str = ""
    datasets: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelProvenance:
    """Complete provenance record for one trained model."""

    schema_version: str
    model_name: str
    model_version: str
    task_type: str
    framework: str
    base_model: str
    model_type: str
    artifact_hash: str
    artifact_uri: str
    dataset_fingerprint: str
    training_params: Dict[str, Any]
    training_params_hash: str
    metrics: Dict[str, float]
    environment: Dict[str, Any]
    label_map: Optional[Dict[int, str]] = None
    # How the training data was drawn and the hash of each split;
    # dataset_fingerprint is sha256_json of this.
    dataset: Optional[Dict[str, Any]] = None
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return ""


def capture_environment() -> EnvironmentInfo:
    """Best-effort snapshot of the host hardware and key library versions.

    Every probe is wrapped defensively so that a missing optional dependency
    (e.g. psutil, torch) never breaks a training run.
    """
    env = EnvironmentInfo(
        python=sys.version.split()[0],
        platform=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        torch=_pkg_version("torch"),
        transformers=_pkg_version("transformers"),
        sklearn=_pkg_version("scikit-learn"),
        datasets=_pkg_version("datasets"),
    )

    try:
        import psutil

        env.cpu_cores = psutil.cpu_count(logical=True) or 0
        env.ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        import os

        env.cpu_cores = os.cpu_count() or 0

    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            env.gpu = torch.cuda.get_device_name(idx)
            props = torch.cuda.get_device_properties(idx)
            env.gpu_vram_gb = round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        pass

    return env
