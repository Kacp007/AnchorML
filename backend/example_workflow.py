"""
Example: Complete workflow for AI model auditing on blockchain
This script demonstrates how to use all components together
"""

import os
import sys

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from model_handler import ModelHandler
from hash_calculator import HashCalculator
from blockchain_adapter import BlockchainAdapter


def example_register_model():
    """Example: Register a new AI model"""
    print("\n" + "="*60)
    print("EXAMPLE 1: Register an AI Model")
    print("="*60)
    
    # Initialize components
    model_handler = ModelHandler(models_dir="../backend/models")
    hash_calc = HashCalculator()
    blockchain = BlockchainAdapter(contract_address="0x5FbDB2315678afecb367f032d93F642f64180aa3")
    
    # Create a sample model
    model_data = b"Sample neural network weights and biases data..."
    model_name = "image_classifier_v1.0.pth"
    
    # Save the model
    model_path = model_handler.save_model(model_data, model_name)
    
    # Compute hash
    model_hash = hash_calc.compute_sha256(model_path)
    
    # Prepare data for blockchain
    blockchain_data = blockchain.prepare_model_data(
        model_name="ImageClassifier",
        model_version="1.0.0",
        model_hash=model_hash,
        model_type="CNN",
        description="ResNet50-based image classifier trained on ImageNet"
    )
    
    # Validate before sending
    if blockchain.validate_model_data(blockchain_data):
        print("\n✓ Data validation successful!")
        print("\nTransaction parameters to send to blockchain:")
        tx_params = blockchain.format_transaction_params(blockchain_data)
        for i, param in enumerate(tx_params):
            print(f"  {i}: {param}")
        
        print("\n📝 Next step: Call registerModel() on the smart contract with these parameters")
        print("   Example using web3.py:")
        print("   tx_hash = contract.functions.registerModel(*tx_params).transact()")


def example_audit_model():
    """Example: Audit an existing model"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Audit an AI Model")
    print("="*60)
    
    hash_calc = HashCalculator()
    blockchain = BlockchainAdapter(contract_address="0x5FbDB2315678afecb367f032d93F642f64180aa3")
    
    # Create audit report
    audit_report = """
    Bias Audit Report
    =================
    Model: ImageClassifier v1.0.0
    Date: 2026-02-07
    
    Results:
    - Gender bias: Not detected
    - Racial bias: Not detected
    - Age bias: Not detected
    
    Overall Score: 95/100
    Status: PASSED
    """
    
    # Hash the audit report
    report_hash = hash_calc.compute_sha256_from_bytes(audit_report.encode())
    
    # Prepare audit data
    audit_data = blockchain.prepare_audit_data(
        model_id=1,  # Assuming model was registered with ID 1
        audit_type="bias",
        result="No significant bias detected across all demographic groups",
        score=95,
        report_hash=report_hash,
        is_passed=True
    )
    
    # Validate
    if blockchain.validate_audit_data(audit_data):
        print("\n✓ Audit data validation successful!")
        print("\nTransaction parameters to send to blockchain:")
        tx_params = blockchain.format_transaction_params(audit_data)
        for i, param in enumerate(tx_params):
            print(f"  {i}: {param}")
        
        print("\n📝 Next step: Call recordAudit() on the ModelAudit contract with these parameters")


def example_verify_model():
    """Example: Verify a model's integrity"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Verify Model Integrity")
    print("="*60)
    
    model_handler = ModelHandler(models_dir="../backend/models")
    hash_calc = HashCalculator()
    
    # List available models
    models = model_handler.list_models()
    print("\nAvailable models:")
    for i, model in enumerate(models, 1):
        print(f"  {i}. {model}")
    
    if models:
        # Verify the first model
        model_name = models[0]
        model_path = model_handler.get_model_path(model_name)
        
        # Compute current hash
        current_hash = hash_calc.compute_sha256(model_path)
        
        # In a real scenario, you would fetch the expected hash from the blockchain
        # For demo purposes, we'll use the current hash
        expected_hash = current_hash
        
        print(f"\nVerifying model: {model_name}")
        print(f"Current hash:  {current_hash}")
        print(f"Expected hash: {expected_hash}")
        
        is_valid = hash_calc.verify_hash(model_path, expected_hash)
        
        if is_valid:
            print("\n✓ Model integrity verified! Hash matches.")
        else:
            print("\n✗ WARNING: Model integrity check failed! Hash mismatch.")
        
        print("\n📝 In production: Compare with hash stored on blockchain using verifyModelHash()")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("AI AUDIT - Complete Workflow Examples")
    print("="*60)
    
    example_register_model()
    example_audit_model()
    example_verify_model()
    
    print("\n" + "="*60)
    print("All examples completed!")
    print("="*60)
    print("\n💡 Integration Tips:")
    print("  1. Deploy contracts: npx hardhat run scripts/deploy.js --network localhost")
    print("  2. Use web3.py to interact with deployed contracts")
    print("  3. Store model files on IPFS for decentralized storage")
    print("  4. Automate audits with CI/CD pipelines")
    print()
