#!/usr/bin/env python3
"""Deprecated alias of ``run_tx_matrix.py`` (kept for one release).

The matrix measures any network, Anvil included, so it is no longer called
the "testnet" matrix. Unlike the old script, a bare invocation now targets
the resolved network (``AI_AUDIT_NETWORK``, else localhost), not Sepolia.
"""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    print("run_testnet_matrix.py is deprecated; use scripts/run_tx_matrix.py", file=sys.stderr)
    sys.argv[0] = str(Path(__file__).with_name("run_tx_matrix.py"))
    runpy.run_path(sys.argv[0], run_name="__main__")
