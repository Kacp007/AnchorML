"""
Network context: everything that depends on which chain a process talks to.

A context is resolved once per process from an environment mapping and a
project root, and is immutable afterwards. It holds the network profile, the
server-side (secret) and browser-safe RPC URLs, the signing key, the contract
deployment, the per-network local state directories and the results naming
policy.

Precedence for every setting, including the network itself::

    explicit argument (--network) > process environment > .env > default

Changing network means resolving a new context (in practice: restarting with
a different setting). Nothing here talks to the chain.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

from anchor_ml.core.networks import PROFILES, NetworkProfile, get_profile, is_well_known_dev_address

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Hardhat/Anvil account #0, the local operator. Public on purpose: it only
# ever signs on the local dev chain (public networks refuse it).
_LOCAL_OPERATOR_KEY = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"

# Settings whose values must never reach a user-visible string.
_SECRET_SETTINGS = ("TESTNET_PRIVATE_KEY", "OPENAI_API_KEY", "HUGGINGFACE_TOKEN")

_ADDRESS_KEYS = (
    ("access", "AccessRegistry", "ACCESS_ADDRESS"),
    ("registry", "AIModelRegistry", "REGISTRY_ADDRESS"),
    ("audit", "ModelAudit", "AUDIT_ADDRESS"),
    ("inference", "InferenceStore", "INFERENCE_ADDRESS"),
)


# ----------------------------------------------------------------------
# Secrets
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Secret:
    """A secret string that never shows up in repr/str/logs."""

    _value: str = field(default="", repr=False)

    def reveal(self) -> str:
        return self._value

    def __bool__(self) -> bool:
        return bool(self._value)

    def __str__(self) -> str:
        return "***" if self._value else ""

    def __repr__(self) -> str:
        return f"Secret({'***' if self._value else ''})"


class Redactor:
    """Removes configured secrets from arbitrary text.

    RPC URLs keep their scheme and host (useful when diagnosing which
    provider failed) but lose path and query, where providers put API keys.
    """

    def __init__(self, rpc_urls: List[str], secrets: List[str]):
        self._replacements: List[Tuple[str, str]] = []
        for url in sorted({u for u in rpc_urls if u}, key=len, reverse=True):
            parts = urlsplit(url)
            tail = url[len(f"{parts.scheme}://{parts.netloc}"):] if parts.netloc else ""
            if tail.strip("/"):
                self._replacements.append((url, f"{parts.scheme}://{parts.netloc}/***"))
                self._replacements.append((tail, "/***"))
        for secret in sorted({s for s in secrets if s and len(s) >= 8}, key=len, reverse=True):
            self._replacements.append((secret, "***"))
            bare = secret[2:] if secret.lower().startswith("0x") else ""
            if len(bare) >= 8:
                self._replacements.append((bare, "***"))

    def __call__(self, text: object) -> str:
        out = str(text)
        for needle, replacement in self._replacements:
            if needle in out:
                out = out.replace(needle, replacement)
        return out


# ----------------------------------------------------------------------
# Deployment
# ----------------------------------------------------------------------

class DeploymentError(RuntimeError):
    """The contracts for the active network cannot be used."""


class MissingDeploymentError(DeploymentError):
    pass


class DeploymentMismatchError(DeploymentError):
    pass


@dataclass(frozen=True)
class Deployment:
    """The four contract addresses of one deployment, and where it lives."""

    access: str
    registry: str
    audit: str
    inference: str
    chain_id: int
    deploy_block: int = 0
    deployer: str = ""
    source: str = ""  # file it came from, or "environment"


def _deployment_from_file(path: Path, profile: NetworkProfile) -> Deployment:
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = [name for _, name, _ in _ADDRESS_KEYS if not data.get(name)]
    if missing:
        raise MissingDeploymentError(
            f"{path.name} has no address for {', '.join(missing)}. Redeploy with "
            f"`{profile.deploy_command}`."
        )
    # Deployment files written before chainId was recorded only ever existed
    # for the local node.
    chain_id = int(data.get("chainId") or profile.chain_id)
    if chain_id != profile.chain_id:
        raise DeploymentMismatchError(
            f"{path} was deployed on chain {chain_id}, but network "
            f"{profile.key!r} is chain {profile.chain_id}. Refusing to use it; "
            f"redeploy with `{profile.deploy_command}`."
        )
    return Deployment(
        **{attr: data[name] for attr, name, _ in _ADDRESS_KEYS},
        chain_id=chain_id,
        deploy_block=int(data.get("deployBlock") or 0),
        deployer=str(data.get("deployer") or ""),
        source=str(path),
    )


def load_deployment(
    profile: NetworkProfile, root: Path, settings: Mapping[str, str]
) -> Deployment:
    """Find the deployment for *profile*.

    ``deployments/<network>.json`` always comes first. The persistent local
    node (``localhost``) also accepts the legacy ``deployed_addresses.json``
    and the ``*_ADDRESS`` settings; every other network ignores them, because
    they hold that node's deployment.
    """
    candidates = [root / "deployments" / f"{profile.key}.json"]
    if profile.has_legacy_state:
        candidates.append(root / "deployed_addresses.json")
    for path in candidates:
        if path.exists():
            return _deployment_from_file(path, profile)
    if profile.has_legacy_state:
        values = {attr: settings.get(env, "") for attr, _, env in _ADDRESS_KEYS}
        if all(values.values()):
            return Deployment(**values, chain_id=profile.chain_id, source="environment")
    raise MissingDeploymentError(
        f"No deployment for {profile.key}: deploy with `{profile.deploy_command}` "
        f"(writes deployments/{profile.key}.json)."
    )


# ----------------------------------------------------------------------
# Local state
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class StateDir:
    """One kind of local state (models, manifests, ...) for one network.

    Writes always go to ``<base>/<network>``. Reads on ``localhost`` also
    look in the flat ``<base>`` that held everything before state was
    namespaced; records already on-chain point at files there.
    """

    base: Path
    network: str
    legacy_fallback: bool = False

    @property
    def primary(self) -> Path:
        return self.base / self.network

    @property
    def legacy(self) -> Optional[Path]:
        return self.base if self.legacy_fallback else None

    def read_dirs(self) -> List[Path]:
        return [self.primary] + ([self.base] if self.legacy_fallback else [])

    def path(self, name: str) -> Path:
        """Where to write *name*."""
        return self.primary / name

    def find(self, name: str) -> Optional[Path]:
        """Where *name* can be read from, namespaced first."""
        for directory in self.read_dirs():
            candidate = directory / name
            if candidate.exists():
                return candidate
        return None

    def resolve(self, name: str) -> Path:
        """An existing file for *name*, else where it would be written."""
        return self.find(name) or self.path(name)

    def glob(self, pattern: str) -> List[Path]:
        """Files matching *pattern*, namespaced first; a name appears once."""
        seen = set()
        out: List[Path] = []
        for directory in self.read_dirs():
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob(pattern)):
                if path.name not in seen:
                    seen.add(path.name)
                    out.append(path)
        return out


@dataclass(frozen=True)
class StatePaths:
    models: StateDir
    manifests: StateDir
    training_params: StateDir
    benchmark_results: StateDir
    # Batch files (leaves of anchored Merkle batches); newer than per-network
    # state, so there is never a legacy flat folder to read.
    batches: StateDir


@dataclass(frozen=True)
class ResultsNaming:
    """File names of benchmark output. Every name starts with the network."""

    network: str
    directory: Path
    legacy_directory: Optional[Path] = None

    def in_dir(self, directory: Path) -> "ResultsNaming":
        return ResultsNaming(self.network, Path(directory))

    def _file(self, stem: str) -> Path:
        return self.directory / f"{self.network}_{stem}"

    # Measurement scenarios (anchor_ml/measurement): per-run files and a
    # cumulative file of complete runs.
    def scenario_raw(self, scenario: str, run_id: str) -> Path:
        return self._file(f"{scenario}_{run_id}_raw.csv")

    def scenario_repetitions(self, scenario: str, run_id: str) -> Path:
        return self._file(f"{scenario}_{run_id}_repetitions.csv")

    def scenario_summary(self, scenario: str, run_id: str) -> Path:
        return self._file(f"{scenario}_{run_id}_summary.csv")

    def scenario_cumulative(self, scenario: str) -> Path:
        return self._file(f"{scenario}.csv")

    def tx_matrix_raw(self, run_id: str) -> Path:
        return self.scenario_raw("tx_matrix", run_id)

    def tx_matrix_summary(self, run_id: str) -> Path:
        return self.scenario_summary("tx_matrix", run_id)

    def tx_matrix_cumulative(self) -> Path:
        return self.scenario_cumulative("tx_matrix")

    def training_matrix_run(self, run_id: str) -> Path:
        return self._file(f"training_matrix_{run_id}.csv")

    def training_matrix_cumulative(self) -> Path:
        return self._file("training_matrix.csv")

    def training_matrix_progress(self) -> Path:
        return self._file("training_matrix_progress.json")

    def general_benchmark(self) -> Path:
        return self._file("general_latest.json")

    def legacy(self, name: str) -> Optional[Path]:
        """A pre-namespacing results file (local network only)."""
        if self.legacy_directory is None:
            return None
        path = self.legacy_directory / name
        return path if path.exists() else None


# ----------------------------------------------------------------------
# Context
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class TxSettings:
    receipt_timeout_s: float
    finality_timeout_s: float
    rpc_request_timeout_s: float
    gas_limit_multiplier: float


@dataclass(frozen=True)
class NetworkContext:
    profile: NetworkProfile
    root: Path
    rpc_url: str = field(repr=False)  # may embed a provider API key
    signing_key: Secret
    deployment: Optional[Deployment]
    deployment_error: Optional[DeploymentError]
    state: StatePaths
    results: ResultsNaming
    tx: TxSettings
    settings: Mapping[str, str] = field(repr=False)
    redact: Redactor = field(repr=False, compare=False)

    @property
    def network(self) -> str:
        return self.profile.key

    @property
    def public_rpc_url(self) -> str:
        """The RPC URL a browser wallet may store. Never the keyed one."""
        return self.profile.public_rpc_url

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def deploy_block(self) -> int:
        return self.deployment.deploy_block if self.deployment else 0

    def require_deployment(self) -> Deployment:
        if self.deployment is not None:
            return self.deployment
        raise self.deployment_error or MissingDeploymentError(
            f"No deployment for {self.network}: deploy with "
            f"`{self.profile.deploy_command}`."
        )

    def setting(self, name: str, default: str = "") -> str:
        return self.settings.get(name, default)

    def check_signing_key(self, private_key: str) -> None:
        """Refuse keys that must never sign on a public chain."""
        if not self.profile.is_public:
            return
        if not private_key:
            raise ValueError(
                f"Network {self.network!r} is public: set TESTNET_PRIVATE_KEY "
                "(a fresh key funded from a faucet) in .env."
            )
        from eth_account import Account

        try:
            address = Account.from_key(private_key).address
        except Exception as exc:
            raise ValueError("TESTNET_PRIVATE_KEY is not a valid private key.") from exc
        if is_well_known_dev_address(address):
            raise ValueError(
                "Refusing to use a well-known Hardhat/Anvil dev key on a public "
                "network: anything sent to it is swept by bots. Generate a new "
                "key for TESTNET_PRIVATE_KEY."
            )

    def describe(self) -> str:
        """One line naming the network, chain and deployment in use."""
        if self.deployment is not None:
            dep = self.deployment.source
        else:
            dep = f"none ({self.deployment_error})" if self.deployment_error else "none"
        return (
            f"Network: {self.profile.display_name} [{self.network}] "
            f"({self.profile.layer}, chain {self.profile.chain_id}) | deployment: {dep}"
        )


def _read_dotenv(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    from dotenv import dotenv_values

    return {k: v for k, v in dotenv_values(path).items() if v is not None}


def _base_dir(root: Path, settings: Mapping[str, str], name: str, default: str) -> Path:
    value = settings.get(name) or default
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def resolve_context(
    network: Optional[str] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    root: Optional[Path] = None,
) -> NetworkContext:
    """Build the context for *network* (or the configured one).

    *environ* defaults to ``os.environ`` and *root* to the repository root;
    ``<root>/.env`` supplies values the environment does not set.
    """
    root = Path(root or PROJECT_ROOT)
    environ = os.environ if environ is None else environ
    settings: Dict[str, str] = {**_read_dotenv(root / ".env"), **dict(environ)}
    # An empty value means "unset" (e.g. BASE_SEPOLIA_RPC_URL= in .env).
    settings = {k: v for k, v in settings.items() if v != ""}

    profile = get_profile(network or settings.get("ANCHOR_ML_NETWORK"))
    # Each profile names its own variable (RPC_URL is the local node's), so a
    # public chain never picks up the local URL.
    rpc_url = settings.get(profile.rpc_env) or profile.default_rpc_url
    if profile.is_public:
        # No fallback: a missing key is reported when a signer is built.
        signing_key = settings.get("TESTNET_PRIVATE_KEY", "")
    else:
        signing_key = settings.get("PRIVATE_KEY") or _LOCAL_OPERATOR_KEY

    deployment: Optional[Deployment] = None
    deployment_error: Optional[DeploymentError] = None
    try:
        deployment = load_deployment(profile, root, settings)
    except DeploymentError as exc:
        deployment_error = exc
    except (OSError, ValueError) as exc:
        deployment_error = DeploymentError(f"Cannot read the {profile.key} deployment: {exc}")

    legacy = profile.has_legacy_state

    def state(setting: str, default: str, legacy_fallback: bool = legacy) -> StateDir:
        return StateDir(_base_dir(root, settings, setting, default), profile.key, legacy_fallback)

    state_paths = StatePaths(
        models=state("MODELS_DIR", "models"),
        manifests=state("MANIFESTS_DIR", "manifests"),
        training_params=state("TRAINING_PARAMS_DIR", "training-params"),
        benchmark_results=state("BENCHMARK_RESULTS_DIR", "benchmark-results"),
        batches=state("BATCHES_DIR", "batches", legacy_fallback=False),
    )
    results = ResultsNaming(
        profile.key,
        state_paths.benchmark_results.primary,
        state_paths.benchmark_results.legacy,
    )
    tx = TxSettings(
        receipt_timeout_s=float(settings.get(
            "TX_RECEIPT_TIMEOUT", "300" if profile.is_public else "120")),
        finality_timeout_s=float(settings.get("FINALITY_TIMEOUT", "1800")),
        rpc_request_timeout_s=float(settings.get("RPC_REQUEST_TIMEOUT", "30")),
        gas_limit_multiplier=float(settings.get("GAS_LIMIT_MULTIPLIER", "1.2")),
    )
    rpc_urls = [settings.get(p.rpc_env, "") for p in PROFILES.values()] + [rpc_url]
    redactor = Redactor(rpc_urls, [settings.get(s, "") for s in _SECRET_SETTINGS] + [
        signing_key if profile.is_public else ""])
    return NetworkContext(
        profile=profile,
        root=root,
        rpc_url=rpc_url,
        signing_key=Secret(signing_key),
        deployment=deployment,
        deployment_error=deployment_error,
        state=state_paths,
        results=results,
        tx=tx,
        settings=settings,
        redact=redactor,
    )

