"""
Training adapters -- one per task family.

Importing this package executes each adapter module so its ``@register``
decorators populate the trainer registry.
"""

import training.adapters.sklearn_text  # noqa: F401
import training.adapters.hf_text_classification  # noqa: F401
import training.adapters.hf_seq2seq  # noqa: F401
import training.adapters.hf_causal_lm  # noqa: F401
