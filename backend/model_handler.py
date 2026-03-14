"""
Model Handler
Downloads and manages AI model files on disk.
"""

import logging
from pathlib import Path
from typing import List, Optional

import requests

logger = logging.getLogger(__name__)


class ModelHandler:
    """Handles downloading, saving and loading AI model files."""

    def __init__(self, models_dir: str = "./models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def download_model(self, url: str, model_name: str) -> str:
        model_path = self.models_dir / model_name
        logger.info("Downloading model from %s", url)

        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()

        with open(model_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        logger.info("Model saved to %s", model_path)
        return str(model_path)

    def save_model(self, model_data: bytes, model_name: str) -> str:
        model_path = self.models_dir / model_name
        with open(model_path, "wb") as f:
            f.write(model_data)
        logger.info("Model saved to %s", model_path)
        return str(model_path)

    def load_model(self, model_name: str) -> bytes:
        model_path = self.models_dir / model_name
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        with open(model_path, "rb") as f:
            return f.read()

    def list_models(self) -> List[str]:
        return [f.name for f in self.models_dir.iterdir() if f.is_file()]

    def get_model_path(self, model_name: str) -> str:
        return str(self.models_dir / model_name)

    def model_exists(self, model_name: str) -> bool:
        return (self.models_dir / model_name).exists()
