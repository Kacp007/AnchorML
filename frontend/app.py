"""
Streamlit main entry point.
Run with:  streamlit run frontend/app.py
"""

import sys
from pathlib import Path

# Ensure the backend package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import streamlit as st

st.set_page_config(
    page_title="AI Audit System",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.title("AI Audit System")
st.sidebar.markdown(
    "Blockchain-backed AI model auditing and inference verification."
)

st.title("AI Audit System")
st.markdown(
    """
    Welcome to the **AI Audit System** -- a blockchain-backed platform for
    registering AI models, recording inference results, and verifying their
    integrity.

    Use the sidebar to navigate between pages:

    - **Dashboard** -- overview of registered models, audits, and inference records
    - **Train Model** -- train a model (scikit-learn or Hugging Face) and register it on-chain
    - **Inference** -- ask a question to an AI model and store the Q&A hash on blockchain
    - **Verify** -- check that a stored inference record has not been tampered with
    - **Benchmarks** -- measure system performance and scalability
    """
)
