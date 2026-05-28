"""
training -- pluggable, task-oriented training adapters behind one registry
and one orchestration service.

Public API::

    from training import (
        TrainingResult, TrainingService,
        get_trainer, list_trainers, get_trainer_class,
    )
"""

from training.base import TrainingResult, BaseTrainer
from training.registry import get_trainer, list_trainers, get_trainer_class
from training.service import (
    TrainingService,
    RegistrationResult,
    TrainAndRegisterResult,
)

# Import concrete adapters so their @register decorators execute.
import training.adapters  # noqa: F401

__all__ = [
    "TrainingResult",
    "BaseTrainer",
    "TrainingService",
    "RegistrationResult",
    "TrainAndRegisterResult",
    "get_trainer",
    "list_trainers",
    "get_trainer_class",
]
