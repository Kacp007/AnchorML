"""Train Model -- task-driven training with provenance and on-chain registration."""

import sys
from pathlib import Path

_FRONTEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_FRONTEND_DIR.parent / "backend"))
sys.path.insert(0, str(_FRONTEND_DIR))

import streamlit as st

from blockchain_service import BlockchainService
from config import Config
from training import TrainingService, get_trainer_class, list_trainers
from components.ui import friendly_error, page_header, section, validate_label

# Group registered trainers by framework family for the UI.
_SKLEARN_KEYS = sorted(k for k in list_trainers() if k.startswith("sklearn/"))
_HF_KEYS = sorted(k for k in list_trainers() if k.startswith("huggingface"))

_HF_LABELS = {
    "huggingface": "Text classification (fine-tune)",
    "huggingface/seq2seq": "Text-to-text / seq2seq (T5, FLAN-T5)",
    "huggingface/causal-lm": "Text generation / causal LM (GPT-2)",
}

page_header(
    "Train model",
    "Train a model behind one unified pipeline. sklearn handles classic "
    "TF-IDF classifiers; Hugging Face fine-tunes transformers for "
    "classification, seq2seq, or generation. Every run produces a provenance "
    "manifest whose hash is anchored on-chain.",
)

col1, col2 = st.columns(2)

with col1:
    family = st.selectbox(
        "Framework",
        ["sklearn", "huggingface"],
        help=(
            "sklearn -- classic ML pipelines (TF-IDF + classifier), fast on CPU.  \n"
            "huggingface -- fine-tune a pretrained transformer (any compatible "
            "Hub checkpoint)."
        ),
    )

    if family == "sklearn":
        backend = st.selectbox(
            "Classifier",
            _SKLEARN_KEYS,
            format_func=lambda k: k.split("/", 1)[1],
            help="Which sklearn classifier runs behind TF-IDF vectorisation.",
        )
    else:
        backend = st.selectbox(
            "Task",
            _HF_KEYS,
            format_func=lambda k: _HF_LABELS.get(k, k),
            help="The task family selects the right training adapter.",
        )

    dataset = st.text_input(
        "Training dataset (Hugging Face Hub ID)",
        value="imdb",
        help=(
            "Dataset id for `datasets.load_dataset(...)`, e.g. imdb, ag_news. "
            "Must expose `train`/`test` with columns text and label."
        ),
    )
    max_samples = st.number_input(
        "Max samples", min_value=100, max_value=50000, value=2000, step=100,
        help="More samples improve accuracy but lengthen training.",
    )

with col2:
    is_hf = family == "huggingface"
    extra_params = {}

    if is_hf:
        defaults = get_trainer_class(backend)(models_dir=Config.MODELS_DIR).default_params
        base_model = st.text_input(
            "Pretrained model to fine-tune (Hub ID)",
            value=str(defaults.get("base_model", "distilbert-base-uncased")),
            help="Any Hub checkpoint compatible with the selected task.",
        )
        extra_params["base_model"] = base_model
        with st.expander("Hyper-parameters"):
            for pname, pdefault in defaults.items():
                if pname == "base_model":
                    continue
                if isinstance(pdefault, bool):
                    extra_params[pname] = st.checkbox(pname, value=pdefault, key=f"hp_{pname}")
                elif isinstance(pdefault, float):
                    extra_params[pname] = st.number_input(
                        pname, value=float(pdefault), format="%.6f", key=f"hp_{pname}"
                    )
                elif isinstance(pdefault, int):
                    extra_params[pname] = st.number_input(
                        pname, value=int(pdefault), step=1, key=f"hp_{pname}"
                    )
                else:
                    extra_params[pname] = st.text_input(
                        pname, value=str(pdefault), key=f"hp_{pname}"
                    )
    else:
        defaults = get_trainer_class(backend)(models_dir=Config.MODELS_DIR).default_params
        base_model = "tfidf"
        st.caption(f"Hyper-parameters for {backend.split('/', 1)[1]}")
        for pname, pdefault in defaults.items():
            if pname == "max_features":
                extra_params[pname] = st.number_input(
                    "TF-IDF max features", min_value=100, max_value=50000,
                    value=int(pdefault), step=100, key=f"hp_{pname}",
                )
            elif isinstance(pdefault, float):
                extra_params[pname] = st.number_input(
                    pname, value=float(pdefault), format="%.4f", key=f"hp_{pname}"
                )
            elif isinstance(pdefault, int):
                extra_params[pname] = st.number_input(
                    pname, value=int(pdefault), step=1, key=f"hp_{pname}"
                )

    model_name = st.text_input(
        "Output name (local file prefix)", value="text_clf",
        help="Names the saved artifact: `{name}_v{version}.joblib` (sklearn) "
        "or folder `{name}_v{version}/` (HF). Allowed: letters, digits, . _ -",
    )
    model_version = st.text_input("Model version", value="1.0.0")

# ---- Hub + registration options ----
section("Storage and registration")
opt1, opt2 = st.columns(2)
with opt1:
    register = st.checkbox("Register on blockchain", value=True)
with opt2:
    push_hub = st.checkbox(
        "Push to Hugging Face Hub", value=False, disabled=not is_hf,
        help="Uploads the model and pins the commit revision in provenance. "
        "Requires HUGGINGFACE_TOKEN (or one entered below). sklearn artifacts "
        "stay local.",
    )

hub_repo_id = None
hub_token = None
if push_hub and is_hf:
    hub_repo_id = st.text_input(
        "Hub repo id", value=f"{Config.HF_HUB_USER or 'user'}/{model_name}",
        help="Target repository, e.g. your-username/model-name.",
    )
    hub_token = st.text_input(
        "Hub token (optional)", value="", type="password",
        help="Leave empty to use HUGGINGFACE_TOKEN from the environment.",
    )

# ---- Train ----
if st.button("Train", type="primary", use_container_width=True):
    errors = []
    if not (dataset or "").strip():
        errors.append("Dataset cannot be empty.")
    for value, field in ((model_name, "Model name"), (model_version, "Model version")):
        e = validate_label(value, field)
        if e:
            errors.append(e)
    if is_hf and not (extra_params.get("base_model") or "").strip():
        errors.append("Base model cannot be empty for the Hugging Face backend.")
    if push_hub and is_hf and not (hub_repo_id or "").strip():
        errors.append("Hub repo id is required when pushing to the Hub.")

    if errors:
        for msg in errors:
            st.error(msg)
        st.stop()

    kwargs = dict(extra_params)
    if push_hub and is_hf:
        kwargs.update({
            "push_to_hub": True,
            "hub_repo_id": hub_repo_id.strip(),
            "hub_token": (hub_token or "").strip() or None,
        })

    bc = None
    if register:
        try:
            bc = BlockchainService()
        except Exception as e:
            st.warning(f"Blockchain unavailable, training without registration: {friendly_error(e)}")

    svc = TrainingService(blockchain_service=bc, models_dir=Config.MODELS_DIR)

    with st.status("Training in progress…", expanded=True) as status:
        status.write("Loading dataset and training (this may take a while)…")
        try:
            outcome = svc.train_and_register(
                backend=backend,
                register=register and bc is not None,
                description=f"Trained on {dataset} ({max_samples} samples)",
                dataset_name=dataset.strip(),
                max_samples=int(max_samples),
                model_name=model_name.strip(),
                model_version=model_version.strip(),
                **kwargs,
            )
        except Exception as e:
            status.update(label="Training failed", state="error")
            st.error(friendly_error(e))
            st.stop()
        status.update(label="Training complete", state="complete", expanded=False)

    result = outcome.training
    st.success("Training complete.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{result.accuracy:.4f}")
    c2.metric("F1 score", f"{result.f1:.4f}")
    c3.metric("Task", result.task_type)

    if result.metrics:
        st.caption("Metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in result.metrics.items()))

    with st.expander("Provenance (hashes, artifact, parameters)", expanded=True):
        st.code(
            f"Model hash:      {result.model_hash}\n"
            f"Dataset hash:    {result.dataset_hash}\n"
            f"Params hash:     {result.training_params_hash}\n"
            f"Artifact URI:    {result.artifact_uri}\n"
            f"Framework/base:  {result.framework} / {result.base_model}"
        )
        st.json(result.training_params)

    reg = outcome.registration
    if reg:
        if reg.model_id is not None:
            gas = reg.gas.get("gas_used") if reg.gas else "n/a"
            st.success(
                f"Registered on-chain. Model ID: {reg.model_id} | "
                f"TX: `{reg.tx_hash}` | gas: {gas}"
            )
        st.code(
            f"Provenance hash: {reg.provenance_hash}\n"
            f"Metadata URI:    {reg.metadata_uri}\n"
            f"Manifest:        {reg.manifest_path}"
        )
        st.info(
            "Save the Model hash above -- you can re-verify the artifact later "
            "on the Verify page."
        )
