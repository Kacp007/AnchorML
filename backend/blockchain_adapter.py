"""
Blockchain Adapter
Prepares data for blockchain storage and interacts with smart contracts
"""

from typing import Dict, Any, Optional
from datetime import datetime
import json


class BlockchainAdapter:
    """Adapter for preparing data to be stored on blockchain"""
    
    def __init__(self, contract_address: Optional[str] = None):
        """
        Initialize BlockchainAdapter
        
        Args:
            contract_address: Address of the deployed smart contract
        """
        self.contract_address = contract_address
    
    def prepare_model_data(
        self,
        model_name: str,
        model_version: str,
        model_hash: str,
        model_type: str,
        description: str
    ) -> Dict[str, Any]:
        """
        Prepare AI model data for blockchain registration
        
        Args:
            model_name: Name of the AI model
            model_version: Version of the model
            model_hash: SHA256 hash of the model file
            model_type: Type of the model (e.g., CNN, RNN, Transformer)
            description: Description of the model
            
        Returns:
            Dictionary containing prepared data for blockchain
        """
        # Convert hash to bytes32 format (remove '0x' if present and ensure it's 32 bytes)
        if model_hash.startswith('0x'):
            model_hash_clean = model_hash[2:]
        else:
            model_hash_clean = model_hash
        
        # Ensure hash is 64 characters (32 bytes in hex)
        if len(model_hash_clean) != 64:
            raise ValueError(f"Invalid hash length: {len(model_hash_clean)}. Expected 64 characters.")
        
        model_hash_bytes32 = '0x' + model_hash_clean
        
        prepared_data = {
            'modelName': model_name,
            'modelVersion': model_version,
            'modelHash': model_hash_bytes32,
            'modelType': model_type,
            'description': description,
            'timestamp': datetime.now().isoformat(),
            'metadata': {
                'prepared_at': datetime.now().isoformat(),
                'contract_address': self.contract_address
            }
        }
        
        print(f"Prepared model data for blockchain:")
        print(json.dumps(prepared_data, indent=2))
        
        return prepared_data
    
    def prepare_audit_data(
        self,
        model_id: int,
        audit_type: str,
        result: str,
        score: int,
        report_hash: str,
        is_passed: bool
    ) -> Dict[str, Any]:
        """
        Prepare audit data for blockchain storage
        
        Args:
            model_id: ID of the model being audited
            audit_type: Type of audit (e.g., "bias", "performance", "security")
            result: Audit result summary
            score: Numeric score (0-100)
            report_hash: Hash of the full audit report
            is_passed: Whether the audit passed
            
        Returns:
            Dictionary containing prepared audit data
        """
        if not 0 <= score <= 100:
            raise ValueError(f"Score must be between 0 and 100, got {score}")
        
        audit_data = {
            'modelId': model_id,
            'auditType': audit_type,
            'result': result,
            'score': score,
            'reportHash': report_hash,
            'isPassed': is_passed,
            'timestamp': datetime.now().isoformat(),
            'metadata': {
                'prepared_at': datetime.now().isoformat(),
                'contract_address': self.contract_address
            }
        }
        
        print(f"Prepared audit data for blockchain:")
        print(json.dumps(audit_data, indent=2))
        
        return audit_data
    
    def format_transaction_params(self, data: Dict[str, Any]) -> list:
        """
        Format data dictionary into transaction parameters list
        
        Args:
            data: Data dictionary
            
        Returns:
            List of transaction parameters
        """
        # This would be customized based on the smart contract function signature
        params = []
        
        if 'modelName' in data:
            # Model registration parameters
            params = [
                data['modelName'],
                data['modelVersion'],
                data['modelHash'],
                data['modelType'],
                data['description']
            ]
        elif 'modelId' in data:
            # Audit parameters
            params = [
                data['modelId'],
                data['auditType'],
                data['result'],
                data['score'],
                data['reportHash'],
                data['isPassed']
            ]
        
        return params
    
    def validate_model_data(self, data: Dict[str, Any]) -> bool:
        """
        Validate model data before sending to blockchain
        
        Args:
            data: Model data dictionary
            
        Returns:
            True if valid, raises ValueError otherwise
        """
        required_fields = ['modelName', 'modelVersion', 'modelHash', 'modelType', 'description']
        
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Missing required field: {field}")
            if not data[field]:
                raise ValueError(f"Field cannot be empty: {field}")
        
        # Validate hash format
        hash_value = data['modelHash']
        if hash_value.startswith('0x'):
            hash_value = hash_value[2:]
        
        if len(hash_value) != 64:
            raise ValueError(f"Invalid hash format. Expected 64 hex characters, got {len(hash_value)}")
        
        try:
            int(hash_value, 16)
        except ValueError:
            raise ValueError("Hash must be a valid hexadecimal string")
        
        return True
    
    def validate_audit_data(self, data: Dict[str, Any]) -> bool:
        """
        Validate audit data before sending to blockchain
        
        Args:
            data: Audit data dictionary
            
        Returns:
            True if valid, raises ValueError otherwise
        """
        required_fields = ['modelId', 'auditType', 'result', 'score', 'reportHash', 'isPassed']
        
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Missing required field: {field}")
        
        if not isinstance(data['modelId'], int) or data['modelId'] <= 0:
            raise ValueError("modelId must be a positive integer")
        
        if not isinstance(data['score'], int) or not 0 <= data['score'] <= 100:
            raise ValueError("score must be an integer between 0 and 100")
        
        if not isinstance(data['isPassed'], bool):
            raise ValueError("isPassed must be a boolean")
        
        return True
