"""
Hash Calculator
Computes cryptographic hashes of AI models for verification
"""

import hashlib
from pathlib import Path
from typing import Union


class HashCalculator:
    """Calculates cryptographic hashes for AI models"""
    
    @staticmethod
    def compute_sha256(file_path: Union[str, Path]) -> str:
        """
        Compute SHA256 hash of a file
        
        Args:
            file_path: Path to the file
            
        Returns:
            Hexadecimal SHA256 hash string
        """
        sha256_hash = hashlib.sha256()
        
        with open(file_path, "rb") as f:
            # Read the file in chunks to handle large files
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        
        hash_hex = sha256_hash.hexdigest()
        print(f"SHA256 hash: {hash_hex}")
        return hash_hex
    
    @staticmethod
    def compute_sha256_from_bytes(data: bytes) -> str:
        """
        Compute SHA256 hash from bytes
        
        Args:
            data: Data bytes
            
        Returns:
            Hexadecimal SHA256 hash string
        """
        sha256_hash = hashlib.sha256(data)
        hash_hex = sha256_hash.hexdigest()
        print(f"SHA256 hash: {hash_hex}")
        return hash_hex
    
    @staticmethod
    def compute_md5(file_path: Union[str, Path]) -> str:
        """
        Compute MD5 hash of a file
        
        Args:
            file_path: Path to the file
            
        Returns:
            Hexadecimal MD5 hash string
        """
        md5_hash = hashlib.md5()
        
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                md5_hash.update(byte_block)
        
        hash_hex = md5_hash.hexdigest()
        print(f"MD5 hash: {hash_hex}")
        return hash_hex
    
    @staticmethod
    def verify_hash(file_path: Union[str, Path], expected_hash: str, 
                   algorithm: str = 'sha256') -> bool:
        """
        Verify if a file matches an expected hash
        
        Args:
            file_path: Path to the file
            expected_hash: Expected hash value
            algorithm: Hash algorithm to use ('sha256' or 'md5')
            
        Returns:
            True if hash matches, False otherwise
        """
        if algorithm.lower() == 'sha256':
            actual_hash = HashCalculator.compute_sha256(file_path)
        elif algorithm.lower() == 'md5':
            actual_hash = HashCalculator.compute_md5(file_path)
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        
        return actual_hash.lower() == expected_hash.lower()
    
    @staticmethod
    def hash_to_bytes32(hash_hex: str) -> bytes:
        """
        Convert a hexadecimal hash string to bytes32 format for Solidity
        
        Args:
            hash_hex: Hexadecimal hash string
            
        Returns:
            32 bytes representation
        """
        # Remove '0x' prefix if present
        if hash_hex.startswith('0x'):
            hash_hex = hash_hex[2:]
        
        # Convert to bytes
        return bytes.fromhex(hash_hex)
    
    @staticmethod
    def bytes32_to_hex(bytes32: bytes) -> str:
        """
        Convert bytes32 to hexadecimal string
        
        Args:
            bytes32: 32 bytes
            
        Returns:
            Hexadecimal string with '0x' prefix
        """
        return '0x' + bytes32.hex()
