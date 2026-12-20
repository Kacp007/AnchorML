"""The ``anchor-ml`` command (also ``python -m anchor_ml``).

``app`` holds the command group; each module below adds its commands:

* ``models``: ``train``, ``list-trainers``, ``list-models``;
* ``inference``: ``infer``, ``list-records``;
* ``verify``: ``verify``, ``verify-proof``;
* ``measure``: ``measure list``, ``measure run`` (scenarios XI-XIV);
* ``training_matrix``: ``training-matrix``;
* ``benchmark``: ``benchmark`` (the synthetic suite).
"""

from anchor_ml.cli.app import cli, main
from anchor_ml.cli import benchmark, inference, measure, models, training_matrix, verify  # noqa: F401  (register commands)

__all__ = ["cli", "main"]
