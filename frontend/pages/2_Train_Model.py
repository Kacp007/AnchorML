"""Train Model -- train and register a model on-chain."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "backend"))

import streamlit as st
from blockchain_service import BlockchainService
from config import Config
from trainer import Trainer

st.set_page_config(page_title="Train Model", layout="wide")
st.title("Train Model")
st.markdown("Train a text classification model and register it on the blockchain.")

with st.form("train_form"):
    col1, col2 = st.columns(2)
    with col1:
        backend = st.selectbox("Training Backend", ["sklearn", "huggingface"])
        dataset = st.text_input(
            "Dataset (HuggingFace ID)",
            value="imdb",
            help="Exact Hub ID, e.g. imdb · ag_news · stanfordnlp/sst2",
        )
        max_samples = st.number_input(
            "Max Samples", min_value=100, max_value=50000, value=2000, step=100
        )
    with col2:
        base_model = st.text_input(
            "Base Model (HF fine-tuning only)",
            value="distilbert-base-uncased",
            help="Exact Hub ID, e.g. distilbert-base-uncased · roberta-base · google/electra-small-discriminator",
        )
        model_name = st.text_input("Model Name (label)", value="text_clf")
        model_version = st.text_input("Model Version", value="1.0.0")
        register = st.checkbox("Register on blockchain", value=True)

    submitted = st.form_submit_button("Train", type="primary", use_container_width=True)

if submitted:
    trainer = Trainer(models_dir=Config.MODELS_DIR)
    with st.spinner("Training in progress…"):
        if backend == "sklearn":
            result = trainer.train_sklearn(
                dataset_name=dataset,
                max_samples=max_samples,
                model_name=model_name,
                model_version=model_version,
            )
        else:
            result = trainer.train_huggingface(
                base_model=base_model,
                dataset_name=dataset,
                max_samples=max_samples,
                model_name=model_name,
                model_version=model_version,
            )

    st.success("Training complete!")

    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{result.accuracy:.4f}")
    c2.metric("F1 Score", f"{result.f1:.4f}")
    c3.metric("Model Type", result.model_type)

    with st.expander("Hashes & Metadata"):
        st.code(f"Model hash:   {result.model_hash}")
        st.code(f"Dataset hash: {result.dataset_hash}")
        st.code(f"Params hash:  {result.training_params_hash}")
        st.json(result.training_params)

    if register:
        try:
            bc = BlockchainService()
            res = bc.register_model(
                model_name=result.model_name,
                model_version=result.model_version,
                model_hash=result.model_hash,
                dataset_hash=result.dataset_hash,
                training_params=json.dumps(result.training_params),
                accuracy=int(result.accuracy * 10000),
                model_type=result.model_type,
                description=f"Trained on {dataset} ({max_samples} samples)",
            )
            st.success(
                f"Model registered on-chain. "
                f"Model ID: **{res['model_id']}** | TX: `{res['tx_hash']}`"
            )
        except Exception as e:
            st.error(f"Blockchain registration failed: {e}")
