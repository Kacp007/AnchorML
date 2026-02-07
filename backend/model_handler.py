"""
Model Handler
Downloads and manages AI models from various sources
"""

import os
import requests
from pathlib import Path
from typing import Optional
import hashlib


class ModelHandler:
    """Handles downloading and managing AI models"""
    
    def __init__(self, models_dir: str = "./models"):
        """
        Initialize ModelHandler
        
        Args:
            models_dir: Directory to store downloaded models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
    
    def download_model(self, url: str, model_name: str) -> str:
        """
        Download a model from a URL
        
        Args:
            url: URL to download the model from
            model_name: Name to save the model as
            
        Returns:
            Path to the downloaded model file
        """
        model_path = self.models_dir / model_name
        
        print(f"Downloading model from {url}...")
        
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(model_path, 'wb') as f:
                if total_size == 0:
                    f.write(response.content)
                else:
                    downloaded = 0
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            progress = (downloaded / total_size) * 100
                            print(f"Progress: {progress:.2f}%", end='\r')
            
            print(f"\nModel downloaded successfully to {model_path}")
            return str(model_path)
            
        except requests.exceptions.RequestException as e:
            print(f"Error downloading model: {e}")
            raise
    
    def save_model(self, model_data: bytes, model_name: str) -> str:
        """
        Save model data to a file
        
        Args:
            model_data: Raw model data
            model_name: Name to save the model as
            
        Returns:
            Path to the saved model file
        """
        model_path = self.models_dir / model_name
        
        with open(model_path, 'wb') as f:
            f.write(model_data)
        
        print(f"Model saved to {model_path}")
        return str(model_path)
    
    def load_model(self, model_name: str) -> bytes:
        """
        Load a model from disk
        
        Args:
            model_name: Name of the model file
            
        Returns:
            Model data as bytes
        """
        model_path = self.models_dir / model_name
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        with open(model_path, 'rb') as f:
            return f.read()
    
    def list_models(self) -> list:
        """
        List all downloaded models
        
        Returns:
            List of model filenames
        """
        return [f.name for f in self.models_dir.iterdir() if f.is_file()]
    
    def get_model_path(self, model_name: str) -> str:
        """
        Get the full path to a model file
        
        Args:
            model_name: Name of the model
            
        Returns:
            Full path to the model file
        """
        return str(self.models_dir / model_name)
    
    def model_exists(self, model_name: str) -> bool:
        """
        Check if a model exists
        
        Args:
            model_name: Name of the model
            
        Returns:
            True if model exists, False otherwise
        """
        return (self.models_dir / model_name).exists()
