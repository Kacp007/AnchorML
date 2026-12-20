"""
Streamlit main entry point.
Run with:  streamlit run frontend/app.py
"""

import sys
from pathlib import Path

# Ensure this folder is importable so ``import bootstrap`` works regardless of
# how Streamlit launches the script; bootstrap then adds the backend package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap  # noqa: E402,F401  -- sets sys.path (anchor_ml + frontend)

import streamlit as st  # noqa: E402

from components.ui import sidebar_status
from components.wallet import (
    AppRole,
    render_pending_wallet_prompt,
    render_wallet_auth,
    render_wallet_sidebar,
)

st.set_page_config(
    page_title="anchor-ml",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

_pages_dir = Path(__file__).resolve().parent / "pages"

auth = render_wallet_auth()
if auth is None:
    st.stop()

read_pages = [
    st.Page(str(_pages_dir / "1_Dashboard.py"), title="Dashboard", default=True),
    st.Page(str(_pages_dir / "4_Inspect.py"), title="Inspect"),
    st.Page(str(_pages_dir / "6_Blockchain.py"), title="Blockchain"),
]
write_pages = [
    st.Page(str(_pages_dir / "2_Train_Model.py"), title="Train model"),
    st.Page(str(_pages_dir / "3_Inference.py"), title="Inference"),
    st.Page(str(_pages_dir / "5_Benchmarks.py"), title="Benchmarks"),
]
pages = read_pages
if auth.role in (AppRole.AUDITOR, AppRole.ADMIN):
    pages = [read_pages[0], *write_pages, *read_pages[1:]]
if auth.role == AppRole.ADMIN:
    pages.append(
        st.Page(str(_pages_dir / "7_RBAC_Demo.py"), title="Access control")
    )

pg = st.navigation(pages)
render_wallet_sidebar(auth)
sidebar_status()
render_pending_wallet_prompt()
pg.run()
