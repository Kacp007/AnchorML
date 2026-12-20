#!/usr/bin/env python3
"""Train and register the thesis evaluation matrix via the project CLI.

Each row is a single blocking ``cli.py train`` call: the next job starts
only after training, hashing, provenance, and ``registerModel`` have
finished. Registration uses the operator key of the selected network (no
MetaMask): ``PRIVATE_KEY`` locally, ``TESTNET_PRIVATE_KEY`` on a testnet.

The network is resolved like everywhere else (``--network``, else
``AI_AUDIT_NETWORK`` from the environment, else ``.env``, else localhost) and
passed explicitly to every CLI call. It needs a reachable node and a
deployment for that network (``.\\start.ps1`` or ``npm run deploy:base-sepolia``).

Default (sklearn + Hugging Face, including DistilGPT-2)::

    python scripts/run_training_matrix.py --network localhost

Sklearn only, on Base Sepolia::

    python scripts/run_training_matrix.py --network baseSepolia --sklearn-only

Results go to ``benchmark-results/<network>/``:

* ``<network>_training_matrix_<run>.csv``     every row of this run
* ``<network>_training_matrix.csv``           rows trained in any run, appended
* ``<network>_training_matrix_progress.json`` resumable state (skips models
  already registered on that network)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
CLI = BACKEND / "cli.py"
# Network-less progress file written before results were namespaced.
LEGACY_PROGRESS_FILE = "training_matrix.json"

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

# Sklearn + one C-contrast, then Hugging Face (Fast, small samples).
MATRIX: List[Dict[str, Any]] = [
    {
        "id": "S1",
        "group": "sklearn",
        "backend": "sklearn/LogisticRegression",
        "max_samples": 500,
        "model_name": "matrix_logreg_s500",
        "params": {},
        "why": "Tiny baseline artifact; smaller dataset_hash than S2",
    },
    {
        "id": "S2",
        "group": "sklearn",
        "backend": "sklearn/LogisticRegression",
        "max_samples": 2000,
        "model_name": "matrix_logreg_s2000",
        "params": {"C": 1.0},
        "why": "Same trainer as S1, larger data slice",
    },
    {
        "id": "S2b",
        "group": "sklearn",
        "backend": "sklearn/LogisticRegression",
        "max_samples": 2000,
        "model_name": "matrix_logreg_s2000_c10",
        "params": {"C": 10.0},
        "why": "Same data slice as S2; different training_params and model_hash",
    },
    {
        "id": "S3",
        "group": "sklearn",
        "backend": "sklearn/NaiveBayes",
        "max_samples": 2000,
        "model_name": "matrix_nb_s2000",
        "params": {},
        "why": "Different estimator, similar artifact size",
    },
    {
        "id": "S4",
        "group": "sklearn",
        "backend": "sklearn/SVM",
        "max_samples": 2000,
        "model_name": "matrix_svm_s2000",
        "params": {},
        "why": "Linear classifier family contrast",
    },
    {
        "id": "S5",
        "group": "sklearn",
        "backend": "sklearn/RandomForest",
        "max_samples": 2000,
        "model_name": "matrix_rf_s2000",
        "params": {"n_estimators": 50},
        "why": "Larger .joblib; hashing and tampering target",
    },
    {
        "id": "S6",
        "group": "sklearn",
        "backend": "sklearn/GradientBoosting",
        "max_samples": 2000,
        "model_name": "matrix_gb_s2000",
        "params": {"n_estimators": 50},
        "why": "Second tree ensemble for tampering / artifact-size contrast",
    },
    {
        "id": "H1",
        "group": "hf",
        "backend": "huggingface",
        "max_samples": 400,
        "model_name": "matrix_distilbert_s400",
        "params": {
            "base_model": "distilbert-base-uncased",
            "epochs": 1,
            "batch_size": 16,
            "learning_rate": 5e-5,
        },
        "why": "Small transformer, Fast preset",
    },
    {
        "id": "H2",
        "group": "hf",
        "backend": "huggingface",
        "max_samples": 800,
        "model_name": "matrix_distilbert_s800",
        "params": {
            "base_model": "distilbert-base-uncased",
            "epochs": 1,
            "batch_size": 16,
            "learning_rate": 5e-5,
        },
        "why": "Same architecture as H1, more samples",
    },
    {
        "id": "H3",
        "group": "hf",
        "backend": "huggingface/seq2seq",
        "max_samples": 300,
        "model_name": "matrix_flant5_s300",
        "params": {
            "base_model": "google/flan-t5-small",
            "epochs": 1,
            "batch_size": 4,
            "learning_rate": 3e-4,
        },
        "why": "Different architecture and inference path",
    },
    {
        "id": "H4",
        "group": "causal-lm",
        "backend": "huggingface/causal-lm",
        "max_samples": 400,
        "model_name": "matrix_distilgpt2_s400",
        "params": {
            "base_model": "distilgpt2",
            "epochs": 1,
            "batch_size": 4,
            "block_size": 128,
            "learning_rate": 5e-5,
        },
        "why": "Generative path; 400 samples / 1 epoch so the job can finish",
    },
]

_MODEL_LINE = re.compile(
    r"^\[(?P<id>\d+)\]\s+(?P<name>\S+)\s+v(?P<version>\S+)\b",
    re.MULTILINE,
)
_TRAIN_FIELDS = {
    "model_hash": re.compile(r"^Model hash:\s+(\S+)", re.MULTILINE),
    "dataset_hash": re.compile(r"^Dataset hash:\s+(\S+)", re.MULTILINE),
    "provenance_hash": re.compile(r"^Provenance hash:\s+(\S+)", re.MULTILINE),
    "artifact_uri": re.compile(r"^Artifact URI:\s+(\S+)", re.MULTILINE),
    "model_path": re.compile(r"^Model saved to:\s+(\S+)", re.MULTILINE),
}
_REGISTERED = re.compile(
    r"Registered on-chain\s+model_id=(?P<model_id>\d+)\s+tx=(?P<tx>\S+)\s+gas=(?P<gas>\S+)",
)


def _cli_env() -> Dict[str, str]:
    env = os.environ.copy()
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(BACKEND) + (os.pathsep + previous if previous else "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _run_cli(args: Sequence[str], *, check: bool = True, stream: bool = False) -> subprocess.CompletedProcess:
    command = _cli_command(args)
    if not stream:
        return subprocess.run(
            command,
            cwd=str(ROOT),
            env=_cli_env(),
            check=check,
            text=True,
            capture_output=True,
        )
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        env=_cli_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    chunks: List[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        chunks.append(line)
    returncode = process.wait()
    output = "".join(chunks)
    completed = subprocess.CompletedProcess(command, returncode, stdout=output, stderr="")
    if check and returncode != 0:
        raise subprocess.CalledProcessError(returncode, command, output, "")
    return completed


def _train_command(run: Dict[str, Any], *, register: bool) -> List[str]:
    command = [
        "-v",
        "train",
        "--backend", run["backend"],
        "--dataset", "imdb",
        "--max-samples", str(run["max_samples"]),
        "--model-name", run["model_name"],
        "--model-version", "1.0.0",
        "--register" if register else "--no-register",
    ]
    for key, value in (run.get("params") or {}).items():
        command.extend(["-p", f"{key}={json.dumps(value)}"])
    return command


_NETWORK: Optional[str] = None  # set once in main(); passed to every CLI call


def _cli_command(args: Sequence[str]) -> List[str]:
    return [sys.executable, str(CLI), "--network", str(_NETWORK), *args]


def _format_cli(args: Sequence[str]) -> str:
    return subprocess.list2cmdline(_cli_command(args))


def _listed_models() -> Dict[str, int]:
    """Return ``{(name, version): model_id}`` currently on chain."""
    try:
        result = _run_cli(["list-models"], check=True)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"Could not list registered models on {_NETWORK}. Is the node "
            f"reachable and are the contracts deployed?\n{exc.stderr or exc.stdout}"
        ) from exc
    found: Dict[str, int] = {}
    for match in _MODEL_LINE.finditer(result.stdout):
        key = f"{match.group('name')}@{match.group('version')}"
        found[key] = int(match.group("id"))
    return found


def _attach_persisted_metrics(record: Dict[str, Any]) -> Dict[str, Any]:
    """Copy training time and registerModel gas from the telemetry sidecar."""
    from training.benchmark import read_training_telemetry

    model_hash = record.get("model_hash")
    if not model_hash:
        return record
    telemetry = read_training_telemetry(str(model_hash))
    if not telemetry:
        return record
    training = telemetry.get("training") or {}
    registration = telemetry.get("registration") or {}
    record["training_total_ms"] = training.get("total_ms")
    record["registration_total_ms"] = registration.get("total_ms")
    record["sign_ms"] = registration.get("sign_ms")
    record["submit_ms"] = registration.get("submit_ms")
    record["mined_ms"] = registration.get("mined_ms")
    if registration.get("gas_used") is not None:
        record["gas_used"] = registration.get("gas_used")
    if registration.get("tx_cost_eth") is not None:
        record["tx_cost_eth"] = registration.get("tx_cost_eth")
    if registration.get("tx_hash") and not record.get("tx_hash"):
        record["tx_hash"] = registration.get("tx_hash")
    if registration.get("model_id") is not None and record.get("model_id") is None:
        record["model_id"] = registration.get("model_id")
    return record


def _wait_until_on_chain(model_name: str, version: str, timeout_s: float = 60) -> Optional[int]:
    """Poll list-models until this name/version appears (CLI already awaits the receipt)."""
    key = f"{model_name}@{version}"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        listed = _listed_models()
        if key in listed:
            return listed[key]
        time.sleep(1)
    return None


def _parse_train_output(text: str) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {}
    for field, pattern in _TRAIN_FIELDS.items():
        match = pattern.search(text)
        if match:
            parsed[field] = match.group(1)
    registered = _REGISTERED.search(text)
    if registered:
        parsed["model_id"] = int(registered.group("model_id"))
        parsed["tx_hash"] = registered.group("tx")
        gas = registered.group("gas")
        parsed["gas_used"] = int(gas) if gas.isdigit() else gas
    return parsed


def _select_runs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    wanted_ids = {item.strip().upper() for item in args.only} if args.only else None
    selected = []
    for run in MATRIX:
        if wanted_ids is not None:
            if run["id"] in wanted_ids:
                selected.append(run)
            continue
        if run["group"] != "sklearn" and args.sklearn_only:
            continue
        selected.append(run)
    if wanted_ids:
        known = {run["id"] for run in MATRIX}
        missing = wanted_ids - known
        if missing:
            raise SystemExit(f"Unknown run id(s): {', '.join(sorted(missing))}.")
    if not selected:
        raise SystemExit("No runs selected. Check --only / --sklearn-only.")
    return selected


def _load_summary(results) -> Dict[str, Any]:
    for path in (results.training_matrix_progress(), results.legacy(LEGACY_PROGRESS_FILE)):
        if path is None or not path.exists():
            continue
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return {
        "schema_version": "1",
        "network": results.network,
        "dataset": "imdb",
        "runs": {},
    }


def _save_summary(results, payload: Dict[str, Any]) -> None:
    path = results.training_matrix_progress()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["network"] = results.network
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _print_run_metrics(record: Dict[str, Any]) -> None:
    model_id = record.get("model_id", "n/a")
    gas = record.get("gas_used", "n/a")
    train_ms = record.get("training_total_ms", "n/a")
    reg_ms = record.get("registration_total_ms", "n/a")
    print(
        f"    persisted  model_id={model_id}  train={train_ms} ms  "
        f"register={reg_ms} ms  gas={gas}"
    )


def _print_summary_table(payload: Dict[str, Any]) -> None:
    print("\n=== matrix results ===")
    print(f"{'id':<5} {'status':<22} {'model':<6} {'train_ms':>12} {'reg_ms':>10} {'gas':>12}")
    for run_id, record in (payload.get("runs") or {}).items():
        print(
            f"{run_id:<5} {str(record.get('status', '')):<22} "
            f"{str(record.get('model_id', '')):<6} "
            f"{str(record.get('training_total_ms', '')):>12} "
            f"{str(record.get('registration_total_ms', '')):>10} "
            f"{str(record.get('gas_used', '')):>12}"
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    from core.networks import PROFILES

    parser = argparse.ArgumentParser(
        description="Train and register the evaluation matrix through backend/cli.py",
    )
    parser.add_argument(
        "--network",
        choices=list(PROFILES),
        default=None,
        help="Chain to register on (default: AI_AUDIT_NETWORK, else localhost).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="ID",
        help="Run these ids only (e.g. S1 S2 H1).",
    )
    parser.add_argument(
        "--sklearn-only",
        action="store_true",
        help="Skip Hugging Face rows (S1–S6 and S2b only).",
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="Train only; do not send registerModel transactions.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Train even if that name/version is already registered.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on the first failed CLI invocation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the CLI commands and exit.",
    )
    args = parser.parse_args(argv)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    global _NETWORK
    from core.config import activate_network
    from training import matrix_report

    args = parse_args(argv)
    ctx = activate_network(args.network)
    _NETWORK = ctx.network
    results = ctx.results
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs = _select_runs(args)
    register = not args.no_register

    print(ctx.describe())
    print(f"{len(runs)} run(s) selected: {', '.join(run['id'] for run in runs)}")
    print("Jobs run one after another; the next starts only after train + "
          "registerModel have both finished.")
    if args.dry_run:
        for run in runs:
            print(f"\n# {run['id']}  {run['why']}")
            print(_format_cli(_train_command(run, register=register)))
        return 0

    existing = _listed_models() if register and not args.force else {}
    summary = _load_summary(results)
    failures = 0
    csv_rows: List[Dict[str, Any]] = []

    def save(record: Dict[str, Any]) -> None:
        summary["runs"][record["id"]] = record
        _save_summary(results, summary)
        finished = datetime.now(timezone.utc).isoformat()
        csv_rows.append(matrix_report.csv_row(run_id, ctx, record, finished))
        matrix_report.write_run(results, run_id, csv_rows)

    for index, run in enumerate(runs, start=1):
        key = f"{run['model_name']}@1.0.0"
        print(f"\n==> [{index}/{len(runs)}] {run['id']}  {run['backend']}  "
              f"n={run['max_samples']}  {run['why']}")
        if not args.force and key in existing:
            print(f"    skip: already registered as model #{existing[key]}")
            save({
                **run,
                "status": "skipped",
                "model_id": existing[key],
                "model_version": "1.0.0",
            })
            continue

        command = _train_command(run, register=register)
        print(f"    {_format_cli(command)}")
        print("    waiting for this pipeline to finish (train, hash, register)…")
        try:
            completed = _run_cli(command, check=True, stream=True)
        except subprocess.CalledProcessError as exc:
            failures += 1
            combined = (exc.stdout or "") + (exc.stderr or "")
            print(combined[-4000:] if combined else f"    CLI exited {exc.returncode}")
            save({
                **run,
                "status": "failed",
                "returncode": exc.returncode,
                "model_version": "1.0.0",
            })
            if args.fail_fast:
                break
            continue

        parsed = _parse_train_output(completed.stdout)
        record = {
            **run,
            "status": "ok",
            "model_version": "1.0.0",
            **parsed,
        }
        if register:
            on_chain_id = parsed.get("model_id")
            if on_chain_id is None:
                print("    waiting for the model to appear on-chain…")
                on_chain_id = _wait_until_on_chain(run["model_name"], "1.0.0")
                if on_chain_id is not None:
                    record["model_id"] = on_chain_id
                else:
                    record["status"] = "trained_not_registered"
                    print("    warning: CLI finished but the model is not on-chain yet")
        if record.get("model_id") is not None:
            existing[key] = record["model_id"]
        record = _attach_persisted_metrics(record)
        save(record)
        _print_run_metrics(record)

    _print_summary_table(summary)
    cumulative = matrix_report.append_completed(results, csv_rows)
    print(f"\nRun CSV:     {results.training_matrix_run(run_id)}")
    print(f"Cumulative:  {cumulative or 'not updated (nothing trained in this run)'}")
    print(f"Progress:    {results.training_matrix_progress()}")
    print("Open Inspect in the UI and select each model_id to review gas and latency.")
    if failures:
        print(f"{failures} run(s) failed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
