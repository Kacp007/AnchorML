"""Train Model -- task-driven training with provenance and on-chain registration."""

import json
from datetime import datetime
import bootstrap  # noqa: F401  -- sets sys.path (anchor_ml + frontend)

import streamlit as st

from anchor_ml.core.config import Config
from anchor_ml.training import TrainingService, get_trainer_class, list_trainers
from anchor_ml.training.telemetry import update_registration_telemetry
from anchor_ml.training.params_store import attach_registration
from components.ui import (
    dataset_columns,
    explorer_link_md,
    friendly_error,
    get_bc,
    has_gpu,
    hub_repo_feedback,
    open_inspect,
    page_header,
    section,
    validate_label,
)
from components.wallet import (
    begin_wallet_transaction,
    complete_wallet_receipt,
    pending_wallet_operation,
    poll_wallet_transaction,
    wallet_transaction_pending,
)

# Everything about the finished run lives under one key so the result, the
# transaction it still needs, and whether the user has seen it stay in sync.
_RUN_KEY = "training_run"

# Group registered trainers by framework family for the UI.
_SKLEARN_KEYS = sorted(k for k in list_trainers() if k.startswith("sklearn/"))
_HF_KEYS = sorted(k for k in list_trainers() if k.startswith("huggingface"))

_HF_LABELS = {
    "huggingface": "Text classification (fine-tune)",
    "huggingface/seq2seq": "Text-to-text / seq2seq (T5, FLAN-T5)",
    "huggingface/causal-lm": "Text generation / causal LM (GPT-2)",
}

# Sane preset combos so users cannot pick absurd values that overfit or run
# forever. "Custom" unlocks the individual sliders.
_HF_PRESETS = {
    "Fast": {"epochs": 1, "batch_size": 16, "learning_rate": 5e-5},
    "Balanced": {"epochs": 2, "batch_size": 8, "learning_rate": 3e-5},
    "Thorough": {"epochs": 4, "batch_size": 8, "learning_rate": 2e-5},
}

_LR_OPTIONS = [1e-5, 2e-5, 3e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3]

def _clamp(value, lo, hi):
    try:
        return max(lo, min(hi, type(lo)(value)))
    except (TypeError, ValueError):
        return lo


def _nearest(options, value):
    """Snap *value* to the closest entry in *options* (for select_slider)."""
    try:
        return min(options, key=lambda o: abs(o - float(value)))
    except (TypeError, ValueError):
        return options[0]


def _with_default(options, default):
    """Return sorted options guaranteed to contain *default* (exact match)."""
    try:
        return sorted(set(options) | {type(options[0])(default)})
    except (TypeError, ValueError):
        return sorted(options)


def _render_column_param(pname, pdefault, key, columns):
    """Pick a dataset column by name, from the dataset's real schema if known."""
    label = pname.replace("_", " ")
    if not columns:
        return st.text_input(
            label, value=str(pdefault), key=f"{key}_text",
            help="The dataset's schema could not be read, so type the column "
            "name yourself. Training stops immediately if it does not exist.",
        )
    options = list(columns)
    default = str(pdefault)
    if default not in options:
        options = [*options, default]
    return st.selectbox(
        label, options, index=options.index(default), key=f"{key}_pick",
        help="Column of the selected dataset this field is read from.",
    )


def _render_generic_param(pname, pdefault, key, float_format="%.6f"):
    """Fallback widget for a parameter without a bespoke renderer."""
    if isinstance(pdefault, bool):
        return st.checkbox(pname, value=pdefault, key=key)
    if isinstance(pdefault, float):
        return st.number_input(pname, value=float(pdefault), format=float_format, key=key)
    if isinstance(pdefault, int):
        return st.number_input(pname, value=int(pdefault), step=1, min_value=1, key=key)
    return st.text_input(pname, value=str(pdefault), key=key)


def _render_hf_param(pname, pdefault, key_prefix, columns=()):
    """Render one Hugging Face hyper-parameter as a bounded, explained widget."""
    key = f"{key_prefix}_{pname}"
    if pname == "epochs":
        return st.slider(
            "Training epochs", 1, 10, int(_clamp(pdefault, 1, 10)), 1, key=key,
            help="One epoch = one full pass over the data. More epochs can improve "
            "the fit but risk overfitting and take longer.",
        )
    if pname == "batch_size":
        opts = [1, 2, 4, 8, 16, 32]
        return st.select_slider(
            "Batch size", opts, value=_nearest(opts, int(pdefault)), key=key,
            help="Examples processed per step. Larger = faster but needs more "
            "memory; smaller = less memory but noisier updates.",
        )
    if pname == "learning_rate":
        opts = _with_default(_LR_OPTIONS, float(pdefault))
        return st.select_slider(
            "Learning rate", opts, value=_nearest(opts, float(pdefault)),
            format_func=lambda v: f"{v:.0e}", key=key,
            help="Step size for weight updates. Too high diverges, too low learns "
            "slowly. 2e-5 to 5e-5 is typical for transformer fine-tuning.",
        )
    if pname in ("max_source_length", "max_target_length", "block_size"):
        ranges = {
            "max_source_length": (32, 512, 32),
            "max_target_length": (8, 256, 8),
            "block_size": (32, 512, 32),
        }
        lo, hi, step = ranges[pname]
        return st.slider(
            pname.replace("_", " "), lo, hi, int(_clamp(pdefault, lo, hi)), step, key=key,
            help="Maximum number of tokens kept. Longer captures more context but "
            "uses more memory and time.",
        )
    if pname.endswith("column"):
        return _render_column_param(pname, pdefault, key, columns)
    return _render_generic_param(pname, pdefault, key)


def _render_sklearn_param(pname, pdefault, key_prefix, columns=()):
    """Render one sklearn hyper-parameter as a bounded, explained widget."""
    key = f"{key_prefix}_{pname}"
    if pname.endswith("column"):
        return _render_column_param(pname, pdefault, key, columns)
    if pname == "max_features":
        return st.slider(
            "TF-IDF max features", 1000, 50000, int(_clamp(pdefault, 1000, 50000)),
            1000, key=key,
            help="Size of the vocabulary kept by TF-IDF. Higher captures more words "
            "but adds noise and memory.",
        )
    if pname == "C":
        opts = _with_default([0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0], float(pdefault))
        return st.select_slider(
            "C (inverse regularisation)", opts, value=_nearest(opts, float(pdefault)),
            format_func=lambda v: f"{v:g}", key=key,
            help="Higher C fits the training data harder (risk of overfitting); "
            "lower C regularises more.",
        )
    if pname == "alpha":
        opts = _with_default([0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0], float(pdefault))
        return st.select_slider(
            "alpha (smoothing)", opts, value=_nearest(opts, float(pdefault)),
            format_func=lambda v: f"{v:g}", key=key,
            help="Additive (Laplace) smoothing. Higher = smoother, less overfit.",
        )
    if pname == "n_estimators":
        return st.slider(
            "Number of trees", 50, 500, int(_clamp(pdefault, 50, 500)), 50, key=key,
            help="More trees usually help up to a point, after which they mainly "
            "cost training time.",
        )
    if pname == "learning_rate":
        opts = _with_default([0.01, 0.05, 0.1, 0.2, 0.3], float(pdefault))
        return st.select_slider(
            "Learning rate", opts, value=_nearest(opts, float(pdefault)),
            format_func=lambda v: f"{v:g}", key=key,
            help="Shrinks each tree's contribution. Lower generalises better but "
            "needs more trees.",
        )
    return _render_generic_param(pname, pdefault, key, float_format="%.4f")


def _submit_registration(run) -> None:
    """Hand the registerModel transaction to MetaMask for signing.

    The payload commits to the model and provenance hashes, which only exist
    once training has finished -- so signing is always the step after the run,
    never a gate in front of it.
    """
    result = run["outcome"].training
    reg = run["outcome"].registration
    tx = get_bc().build_register_model_transaction(
        model_name=result.model_name,
        model_version=result.model_version,
        model_hash=result.model_hash,
        dataset_hash=result.dataset_hash,
        training_params=json.dumps(result.training_params),
        accuracy=int(result.accuracy * 10000),
        model_type=result.model_type,
        description=run["description"],
        provenance_hash=reg.provenance_hash,
        metadata_uri=reg.metadata_uri,
    )
    run.pop("registration_error", None)
    begin_wallet_transaction(
        "register-model",
        tx,
        label=f"Register {result.model_name} v{result.model_version} on-chain",
    )


def _show_result_metrics(result):
    """Display the metrics that actually matter for the trained task."""
    metrics = result.metrics or {}
    c1, c2, c3 = st.columns(3)
    if result.task_type == "text-classification":
        c1.metric("Accuracy", f"{result.accuracy:.4f}")
        c2.metric("F1 score", f"{result.f1:.4f}")
        c3.metric("Task", result.task_type)
    else:
        numeric = [(k, v) for k, v in metrics.items() if isinstance(v, (int, float))]
        # Prefer loss / perplexity style metrics for generative tasks.
        priority = ("perplexity", "eval_loss", "train_loss", "loss")
        numeric.sort(key=lambda kv: (priority.index(kv[0]) if kv[0] in priority else 99))
        for col, (k, v) in zip((c1, c2), numeric[:2]):
            col.metric(k.replace("_", " "), f"{v:.4f}")
        c3.metric("Task", result.task_type)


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

    st.session_state.setdefault("train_dataset", "imdb")
    dataset = st.text_input(
        "Training dataset (Hugging Face Hub ID)",
        key="train_dataset",
        help=(
            "Dataset id for `datasets.load_dataset(...)`, e.g. imdb, ag_news. "
            "Classification/seq2seq use the `train` and `test` splits; causal-LM "
            "uses only `train`. Which of its columns are used is configurable "
            "on the right."
        ),
    )
    hub_repo_feedback(dataset, "dataset")

    available_columns, column_note = dataset_columns(dataset)
    if available_columns:
        st.caption(f"Columns in this dataset: `{'`, `'.join(available_columns)}`")
    elif (dataset or "").strip():
        st.caption(f":orange[!] {column_note}")
    max_samples = st.slider(
        "Max samples", min_value=100, max_value=50000, value=2000, step=100,
        help="How many rows to load per split. More samples improve accuracy but "
        "lengthen training time.",
    )

with col2:
    is_hf = family == "huggingface"
    extra_params = {}
    defaults = get_trainer_class(backend).default_params()

    if is_hf:
        if not has_gpu():
            st.warning(
                "No GPU detected -- transformer fine-tuning runs on CPU and can be "
                "slow. Use a small base model, few epochs, and a modest sample count.",
                icon="⚠️",
            )
        # Key the field per task so switching tasks shows that task's default.
        bm_key = f"base_model_{backend}"
        st.session_state.setdefault(
            bm_key, str(defaults.get("base_model", "distilbert-base-uncased"))
        )
        base_model = st.text_input(
            "Pretrained model to fine-tune (Hub ID)",
            key=bm_key,
            help="A pretrained checkpoint from the Hugging Face Hub (e.g. "
            "distilbert-base-uncased) that this task fine-tunes. It must match the "
            "selected task's architecture: classification, seq2seq, or causal-LM.",
        )
        hub_repo_feedback(base_model, "model")
        extra_params["base_model"] = base_model

        preset = st.radio(
            "Training preset", ["Balanced", "Fast", "Thorough", "Custom"],
            horizontal=True,
            help="Presets pick sane epochs / batch size / learning rate so training "
            "stays useful and quick. Choose Custom to tune them yourself.",
        )
        if preset != "Custom":
            chosen = _HF_PRESETS[preset]
            extra_params.update(chosen)
            st.caption(
                f"epochs={chosen['epochs']} · batch_size={chosen['batch_size']} · "
                f"learning_rate={chosen['learning_rate']:.0e}"
            )
        else:
            for pname in ("epochs", "batch_size", "learning_rate"):
                if pname in defaults:
                    extra_params[pname] = _render_hf_param(pname, defaults[pname], f"hp_{backend}")

        advanced = [
            p for p in defaults
            if p not in ("base_model", "epochs", "batch_size", "learning_rate")
        ]
        # Column choices decide whether training can run at all, so they are
        # not buried with the tuning knobs.
        column_params = [p for p in advanced if p.endswith("column")]
        for pname in column_params:
            extra_params[pname] = _render_hf_param(
                pname, defaults[pname], f"hp_{backend}", available_columns
            )
        rest = [p for p in advanced if p not in column_params]
        if rest:
            with st.expander("Advanced hyper-parameters"):
                for pname in rest:
                    extra_params[pname] = _render_hf_param(
                        pname, defaults[pname], f"hp_{backend}", available_columns
                    )
    else:
        base_model = "tfidf"
        st.caption(f"Hyper-parameters for {backend.split('/', 1)[1]}")
        for pname, pdefault in defaults.items():
            extra_params[pname] = _render_sklearn_param(
                pname, pdefault, f"hp_{backend}", available_columns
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

# ---- Complete a browser-signed registration from a previous rerun ----
# The outcome of this lives in the results section below, so that the state of
# the run and the state of its transaction are always read together.
registration_tx = poll_wallet_transaction("register-model")
if registration_tx.status == "error":
    if st.session_state.get(_RUN_KEY):
        st.session_state[_RUN_KEY]["registration_error"] = registration_tx.error
elif registration_tx.status == "success":
    try:
        bc = get_bc()
        receipt_data = complete_wallet_receipt(
            registration_tx.tx_hash, key="register-model"
        )
        run = st.session_state.get(_RUN_KEY)
        outcome = run["outcome"] if run else None
        if outcome and outcome.registration:
            run.pop("registration_error", None)
            outcome.registration.model_id = bc.model_id_from_last_receipt()
            outcome.registration.tx_hash = registration_tx.tx_hash
            outcome.registration.gas = receipt_data
            try:
                update_registration_telemetry(
                    outcome.training.model_hash,
                    model_id=outcome.registration.model_id,
                    tx_hash=registration_tx.tx_hash,
                    receipt=outcome.registration.gas,
                )
            except Exception:
                st.warning(
                    "The model was registered, but its local performance "
                    "telemetry could not be updated."
                )
            try:
                attach_registration(
                    outcome.training.model_hash,
                    model_id=outcome.registration.model_id,
                )
            except Exception:
                st.warning(
                    "The model was registered, but its local training "
                    "parameter snapshot could not be linked to the model ID."
                )
        st.rerun()
    except Exception as exc:
        st.error(friendly_error(exc))

# ---- Train ----
st.caption(
    "Training runs here in two steps: the model is trained and hashed locally, "
    "then -- if registration is on -- MetaMask asks you to sign the transaction "
    "that anchors those hashes on-chain. Leaving the page mid-run is safe; the "
    "result is kept and shown when you come back."
)
_pending_wallet = pending_wallet_operation()
if _pending_wallet:
    st.caption(f"Train is paused until MetaMask finishes: {_pending_wallet['label']}.")
if st.button(
    "Train",
    type="primary",
    width="stretch",
    disabled=bool(_pending_wallet),
):
    errors = []
    if not (dataset or "").strip():
        errors.append("Dataset cannot be empty.")
    for value, field in ((model_name, "Model name"), (model_version, "Model version")):
        error = validate_label(value, field)
        if error:
            errors.append(error)
    if is_hf and not (extra_params.get("base_model") or "").strip():
        errors.append("Base model cannot be empty for the Hugging Face backend.")
    if push_hub and is_hf and not (hub_repo_id or "").strip():
        errors.append("Hub repo id is required when pushing to the Hub.")
    for pname, chosen in extra_params.items():
        if pname.endswith("column") and available_columns and chosen not in available_columns:
            errors.append(
                f"{pname.replace('_', ' ').capitalize()}: '{chosen}' is not a "
                f"column of {dataset}. Available: {', '.join(available_columns)}."
            )
    if errors:
        for message in errors:
            st.error(message)
        st.stop()

    kwargs = dict(extra_params)
    if push_hub and is_hf:
        kwargs.update({
            "push_to_hub": True,
            "hub_repo_id": hub_repo_id.strip(),
            "hub_token": (hub_token or "").strip() or None,
        })

    # Drop the previous run now: a stale result must never sit next to a
    # progress bar as if it belonged to the run that is starting.
    st.session_state.pop(_RUN_KEY, None)
    description = f"Trained on {dataset} ({max_samples} samples)"

    svc = TrainingService(blockchain_service=None, models_dir=Config.MODELS_DIR)
    with st.status("Training in progress…", expanded=True) as status:
        status.write("Loading dataset and training (this may take a while)…")
        try:
            outcome = svc.train_and_register(
                backend=backend,
                register=register,
                description=description,
                dataset_name=dataset.strip(),
                max_samples=int(max_samples),
                model_name=model_name.strip(),
                model_version=model_version.strip(),
                **kwargs,
            )
        except Exception as exc:
            status.update(label="Training failed", state="error")
            st.error(friendly_error(exc))
            st.stop()
        # Save before touching any widget: if the user has navigated away,
        # Streamlit aborts the script at the next UI call, and an unsaved
        # outcome would be lost after the training had already been paid for.
        st.session_state[_RUN_KEY] = {
            "outcome": outcome,
            "description": description,
            "finished_at": datetime.now().strftime("%H:%M:%S"),
            "shown": False,
        }
        status.update(label="Training complete", state="complete", expanded=False)
        # Only reached while the page is still rendering; if the user has
        # navigated away the line above ends the script and the run stays
        # unseen, which the results section calls out on their return.
        st.session_state[_RUN_KEY]["shown"] = True

    if register and outcome.registration:
        try:
            _submit_registration(st.session_state[_RUN_KEY])
        except Exception as exc:
            st.error(friendly_error(exc))

run = st.session_state.get(_RUN_KEY)
if run:
    outcome = run["outcome"]
    result = outcome.training
    if not run["shown"]:
        st.info("This run finished while you were on another page.")
        run["shown"] = True
    st.success(
        f"Training complete: **{result.model_name} v{result.model_version}** "
        f"({result.framework}), finished at {run['finished_at']}."
    )
    _show_result_metrics(result)
    if result.metrics:
        with st.expander("All metrics"):
            st.json({
                key: (round(value, 6) if isinstance(value, (int, float)) else value)
                for key, value in result.metrics.items()
            })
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
    if reg is None:
        st.info(
            "Not registered on-chain -- registration was switched off for this "
            "run, so no provenance manifest was written either. Only the model "
            "artifact exists."
        )
    else:
        if reg.model_id is not None:
            gas = reg.gas.get("gas_used") if reg.gas else "n/a"
            st.success(
                f"Registered on-chain. Model ID: {reg.model_id} | "
                f"TX: `{reg.tx_hash}` | gas: {gas} {explorer_link_md(reg.tx_hash)}"
            )
            if st.button("Inspect this model", key="train_inspect_model"):
                open_inspect(model_id=reg.model_id, query_hash=result.model_hash)
        elif wallet_transaction_pending("register-model"):
            st.info("Waiting for you to confirm the registration in MetaMask.")
        else:
            already = get_bc().find_model_by_hash(result.model_hash)
            if already is not None:
                outcome.registration.model_id = already.model_id
                st.success(
                    f"Registered on-chain as model ID {already.model_id}. "
                    "MetaMask reported a later replay as failed, but the "
                    "original transaction had already mined."
                )
                if st.button("Inspect this model", key="train_inspect_existing"):
                    open_inspect(model_id=already.model_id, query_hash=result.model_hash)
            else:
                rejected = run.get("registration_error")
                st.warning(
                    "Not anchored on-chain: "
                    + (
                        f"MetaMask rejected the registration ({rejected})."
                        if rejected
                        else "the registration transaction has not been signed."
                    )
                    + " The model is trained and its manifest is written, but "
                    "nothing verifiable exists on the chain until you sign.",
                    icon="⚠️",
                )
                if st.button("Sign the registration now", type="primary"):
                    try:
                        _submit_registration(run)
                    except Exception as exc:
                        st.error(friendly_error(exc))
        st.code(
            f"Provenance hash: {reg.provenance_hash}\n"
            f"Metadata URI:    {reg.metadata_uri}\n"
            f"Manifest:        {reg.manifest_path}"
        )
