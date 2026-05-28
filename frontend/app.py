"""
Streamlit main entry point.
Run with:  streamlit run frontend/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import streamlit as st

st.set_page_config(
    page_title="AI Audit",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

_pages_dir = Path(__file__).resolve().parent / "pages"

pg = st.navigation(
    [
        st.Page(str(_pages_dir / "1_Dashboard.py"), title="Dashboard", default=True),
        st.Page(str(_pages_dir / "2_Train_Model.py"), title="Train model"),
        st.Page(str(_pages_dir / "3_Inference.py"), title="Inference"),
        st.Page(str(_pages_dir / "4_Verify.py"), title="Verify"),
        st.Page(str(_pages_dir / "5_Benchmarks.py"), title="Benchmarks"),
        st.Page(str(_pages_dir / "6_Blockchain.py"), title="Blockchain"),
    ]
)
pg.run()
