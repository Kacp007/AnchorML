"""Make the backend package and the frontend dir importable.

Imported first by ``app.py`` and every page so the ``sys.path`` plumbing lives
in exactly one place instead of being copy-pasted into each page.
"""

import sys
from pathlib import Path

_FRONTEND_DIR = Path(__file__).resolve().parent

for _p in (_FRONTEND_DIR.parent / "backend", _FRONTEND_DIR):
    _sp = str(_p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)
