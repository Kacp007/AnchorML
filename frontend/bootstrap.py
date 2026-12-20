"""Process setup for the Streamlit app: import paths and the network.

Imported first by ``app.py`` and every page, so this runs once per server
process: it makes ``anchor_ml`` (the repo root) and the frontend importable, resolves the network
like every other entry point (``ANCHOR_ML_NETWORK`` from the environment, else
``.env``, else localhost; an unknown name fails here, loudly), prints it, and
redacts secrets from log output.
"""

import logging
import sys
from pathlib import Path

_FRONTEND_DIR = Path(__file__).resolve().parent

for _p in (_FRONTEND_DIR.parent, _FRONTEND_DIR):
    _sp = str(_p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

from anchor_ml.core.config import activate_network, install_log_redaction  # noqa: E402

CONTEXT = activate_network()
for _logger in (logging.getLogger(), logging.getLogger("streamlit")):
    install_log_redaction(_logger)
print(CONTEXT.describe(), flush=True)
