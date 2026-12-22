"""
The scenarios ``anchor-ml measure run`` can run, by key.

A scenario module registers a builder with :func:`register`; :func:`load`
imports the known modules so their registrations run.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

# Scenario modules, imported by load().
_MODULES = tuple(f"anchor_ml.measurement.scenarios.{name}"
                 for name in ("tx_matrix", "sequential", "batched", "overhead", "hashing"))


@dataclass
class ScenarioOptions:
    """What the shared command line passes to a scenario builder."""

    run_id: Optional[str] = None
    # Batch/series sizes (--k); None: the scenario's own default.
    ks: Optional[List[int]] = None
    # Model artifacts (--artifact), for scenarios that load models.
    artifacts: List[Path] = field(default_factory=list)
    # Existing model id to refer to instead of registering a setup model.
    model_id: Optional[int] = None
    # Operations of the transaction matrix (--ops); None: all of them.
    ops: Optional[List[str]] = None
    # How the hashing scenario evicts files for a cold read (--purge).
    purge: str = "file"


@dataclass(frozen=True)
class ScenarioEntry:
    key: str
    description: str
    build: Callable[..., object]


SCENARIOS: Dict[str, ScenarioEntry] = {}


def register(key: str, description: str):
    """Decorator for ``build(bc, options) -> Scenario``.

    A builder may return a list of scenarios instead (e.g. one per
    artifact); each is run separately, with its own run id and files.
    """

    def decorate(build):
        SCENARIOS[key] = ScenarioEntry(key, description, build)
        return build

    return decorate


def load() -> Dict[str, ScenarioEntry]:
    for module in _MODULES:
        importlib.import_module(module)
    return SCENARIOS
