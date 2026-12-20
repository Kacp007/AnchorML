"""Inspect -- one registered model, every check that applies to it."""

import bootstrap  # noqa: F401  -- sets sys.path (anchor_ml + frontend)

from components.inspect import render_inspect_page

render_inspect_page()
