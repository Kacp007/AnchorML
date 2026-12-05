"""
Centralised configuration loaded from environment / .env file.

The active chain is chosen by ``AI_AUDIT_NETWORK`` (a key of
``core.networks.PROFILES``; default ``localhost``). It decides the RPC URL,
chain id, signing key and which ``deployments/<network>.json`` file supplies
the contract addresses.
"""

import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from core.networks import NetworkProfile, get_profile, is_well_known_dev_key

# backend/core/config.py -> parents[2] is the repository root.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(_PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)

_ANVIL_KEY_0 = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"

_PROFILE: NetworkProfile = get_profile(os.getenv("AI_AUDIT_NETWORK"))


def _rpc_url(profile: NetworkProfile) -> str:
    if profile.is_public:
        # RPC_URL in .env points at the local node; never reuse it here.
        return os.getenv(profile.rpc_env) or profile.default_rpc_url
    return os.getenv("RPC_URL", profile.default_rpc_url)


def _private_key(profile: NetworkProfile) -> str:
    if profile.is_public:
        # No fallback: a missing key is reported when a signer is built.
        return os.getenv("TESTNET_PRIVATE_KEY", "")
    return os.getenv("PRIVATE_KEY", _ANVIL_KEY_0)  # Hardhat/Anvil account #0


class Config:
    PROJECT_ROOT: Path = _PROJECT_ROOT

    # Network selection
    NETWORK: str = _PROFILE.key
    PROFILE: NetworkProfile = _PROFILE
    IS_PUBLIC_NETWORK: bool = _PROFILE.is_public

    # Blockchain
    RPC_URL: str = _rpc_url(_PROFILE)
    PRIVATE_KEY: str = _private_key(_PROFILE)
    CHAIN_ID: int = _PROFILE.chain_id
    SIWE_DOMAIN: str = os.getenv("SIWE_DOMAIN", "localhost:8501")
    SIWE_URI: str = os.getenv("SIWE_URI", "http://localhost:8501")
    SIWE_SESSION_MINUTES: int = int(os.getenv("SIWE_SESSION_MINUTES", "60"))

    # Transaction handling
    TX_RECEIPT_TIMEOUT: int = int(
        os.getenv("TX_RECEIPT_TIMEOUT", "300" if _PROFILE.is_public else "120")
    )
    FINALITY_TIMEOUT: int = int(os.getenv("FINALITY_TIMEOUT", "1800"))
    GAS_LIMIT_MULTIPLIER: float = float(os.getenv("GAS_LIMIT_MULTIPLIER", "1.2"))
    RPC_REQUEST_TIMEOUT: int = int(os.getenv("RPC_REQUEST_TIMEOUT", "30"))

    # Contract addresses. For the local node they may come from .env; public
    # networks read them only from deployments/<network>.json, because the
    # generic *_ADDRESS keys in .env hold the local deployment.
    ACCESS_ADDRESS: str = "" if _PROFILE.is_public else os.getenv("ACCESS_ADDRESS", "")
    REGISTRY_ADDRESS: str = "" if _PROFILE.is_public else os.getenv("REGISTRY_ADDRESS", "")
    AUDIT_ADDRESS: str = "" if _PROFILE.is_public else os.getenv("AUDIT_ADDRESS", "")
    INFERENCE_ADDRESS: str = "" if _PROFILE.is_public else os.getenv("INFERENCE_ADDRESS", "")
    DEPLOY_BLOCK: int = 0
    DEPLOYMENT_FILE: str = ""

    # AI / ML
    HUGGINGFACE_TOKEN: str = os.getenv("HUGGINGFACE_TOKEN", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    # Default OpenAI chat model used by the ChatGPT inference backend.
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Hugging Face Hub (optional model push)
    HF_HUB_USER: str = os.getenv("HF_HUB_USER", "")

    # Paths
    MODELS_DIR: str = os.getenv("MODELS_DIR", str(_PROJECT_ROOT / "models"))
    MANIFESTS_DIR: str = os.getenv("MANIFESTS_DIR", str(_PROJECT_ROOT / "manifests"))
    BENCHMARK_RESULTS_DIR: str = os.getenv(
        "BENCHMARK_RESULTS_DIR", str(_PROJECT_ROOT / "benchmark-results")
    )
    TRAINING_PARAMS_DIR: str = os.getenv(
        "TRAINING_PARAMS_DIR", str(_PROJECT_ROOT / "training-params")
    )
    ARTIFACTS_DIR: Path = _PROJECT_ROOT / "artifacts"
    DEPLOYMENTS_DIR: Path = _PROJECT_ROOT / "deployments"

    @classmethod
    def deployment_path(cls, network: str = "") -> Path:
        return cls.DEPLOYMENTS_DIR / f"{network or cls.NETWORK}.json"

    @classmethod
    def load_deployed_addresses(cls) -> None:
        """Read contract addresses for the active network.

        ``deployments/<network>.json`` is written by ``scripts/deploy.js``. The
        local node also accepts the legacy root ``deployed_addresses.json``.
        """
        candidates = [cls.deployment_path()]
        if not cls.IS_PUBLIC_NETWORK:
            candidates.append(cls.PROJECT_ROOT / "deployed_addresses.json")
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            return
        with open(path) as f:
            data = json.load(f)
        chain_id = data.get("chainId")
        if chain_id is not None and int(chain_id) != cls.CHAIN_ID:
            logger.warning(
                "%s was deployed on chain %s, but network %s is chain %s",
                path.name, chain_id, cls.NETWORK, cls.CHAIN_ID,
            )
        cls.ACCESS_ADDRESS = data.get("AccessRegistry", "") or cls.ACCESS_ADDRESS
        cls.REGISTRY_ADDRESS = data.get("AIModelRegistry", "") or cls.REGISTRY_ADDRESS
        cls.AUDIT_ADDRESS = data.get("ModelAudit", "") or cls.AUDIT_ADDRESS
        cls.INFERENCE_ADDRESS = data.get("InferenceStore", "") or cls.INFERENCE_ADDRESS
        cls.DEPLOY_BLOCK = int(data.get("deployBlock") or 0)
        cls.DEPLOYMENT_FILE = str(path)

    @classmethod
    def validate_signing_key(cls, private_key: str) -> None:
        """Refuse keys that must never sign on a public chain."""
        if not cls.IS_PUBLIC_NETWORK:
            return
        if not private_key:
            raise ValueError(
                f"Network {cls.NETWORK!r} is public: set TESTNET_PRIVATE_KEY "
                "(a fresh key funded from a faucet) in .env."
            )
        if is_well_known_dev_key(private_key):
            raise ValueError(
                "Refusing to use a well-known Hardhat/Anvil dev key on a public "
                "network: anything sent to it is swept by bots. Generate a new "
                "key for TESTNET_PRIVATE_KEY."
            )


Config.load_deployed_addresses()
