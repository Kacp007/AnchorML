"""
AI Audit Backend Package
Provides utilities for handling AI models, computing hashes, and preparing data for blockchain storage
"""

from .model_handler import ModelHandler
from .hash_calculator import HashCalculator
from .blockchain_adapter import BlockchainAdapter

__version__ = "1.0.0"
__all__ = ["ModelHandler", "HashCalculator", "BlockchainAdapter"]
