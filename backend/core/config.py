"""
Centralised configuration loaded from environment / .env file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# backend/core/config.py -> parents[2] is the repository root.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(_PROJECT_ROOT / ".env")


class Config:
    PROJECT_ROOT: Path = _PROJECT_ROOT

    # Blockchain
    RPC_URL: str = os.getenv("RPC_URL", "http://127.0.0.1:8545")
    PRIVATE_KEY: str = os.getenv(
        "PRIVATE_KEY",
        "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80",  # Hardhat account #0
    )
    CHAIN_ID: int = int(os.getenv("CHAIN_ID", "1337"))
    SIWE_DOMAIN: str = os.getenv("SIWE_DOMAIN", "localhost:8501")
    SIWE_URI: str = os.getenv("SIWE_URI", "http://localhost:8501")
    SIWE_SESSION_MINUTES: int = int(os.getenv("SIWE_SESSION_MINUTES", "60"))

    # Contract addresses (populated after deployment via deployed_addresses.json)
    ACCESS_ADDRESS: str = os.getenv("ACCESS_ADDRESS", "")
    REGISTRY_ADDRESS: str = os.getenv("REGISTRY_ADDRESS", "")
    AUDIT_ADDRESS: str = os.getenv("AUDIT_ADDRESS", "")
    INFERENCE_ADDRESS: str = os.getenv("INFERENCE_ADDRESS", "")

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

    @classmethod
    def load_deployed_addresses(cls) -> None:
        """Read contract addresses from deployed_addresses.json when available."""
        import json

        path = cls.PROJECT_ROOT / "deployed_addresses.json"
        if not path.exists():
            return
        with open(path) as f:
            data = json.load(f)
        cls.ACCESS_ADDRESS = data.get("AccessRegistry", "") or cls.ACCESS_ADDRESS
        cls.REGISTRY_ADDRESS = data.get("AIModelRegistry", "") or cls.REGISTRY_ADDRESS
        cls.AUDIT_ADDRESS = data.get("ModelAudit", "") or cls.AUDIT_ADDRESS
        cls.INFERENCE_ADDRESS = data.get("InferenceStore", "") or cls.INFERENCE_ADDRESS


Config.load_deployed_addresses()
