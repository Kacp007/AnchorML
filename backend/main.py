"""
Main Entry Point
Demonstrates the complete workflow of AI model auditing on blockchain
"""

import os
from model_handler import ModelHandler
from hash_calculator import HashCalculator
from blockchain_adapter import BlockchainAdapter


def main():
    """
    Demonstrates the complete workflow:
    1. Download/load an AI model
    2. Compute its hash
    3. Prepare data for blockchain storage
    """
    
    print("=" * 60)
    print("AI Model Auditing on Blockchain - Demo")
    print("=" * 60)
    print()
    
    # Initialize components
    model_handler = ModelHandler(models_dir="./models")
    hash_calculator = HashCalculator()
    blockchain_adapter = BlockchainAdapter(contract_address="0x0000000000000000000000000000000000000000")
    
    # Example 1: Working with a local model file
    print("\n--- Example 1: Create and process a sample model ---\n")
    
    # Create a sample model file for demonstration
    sample_model_name = "sample_model.bin"
    sample_model_data = b"This is a sample AI model binary data. In practice, this would be actual model weights."
    
    model_path = model_handler.save_model(sample_model_data, sample_model_name)
    print(f"Sample model created at: {model_path}")
    
    # Compute hash of the model
    print("\nComputing model hash...")
    model_hash = hash_calculator.compute_sha256(model_path)
    
    # Prepare data for blockchain
    print("\nPreparing data for blockchain...")
    blockchain_data = blockchain_adapter.prepare_model_data(
        model_name="SampleCNN",
        model_version="1.0.0",
        model_hash=model_hash,
        model_type="CNN",
        description="A sample convolutional neural network for image classification"
    )
    
    # Validate the data
    print("\nValidating blockchain data...")
    is_valid = blockchain_adapter.validate_model_data(blockchain_data)
    print(f"Data validation: {'PASSED' if is_valid else 'FAILED'}")
    
    # Format transaction parameters
    print("\nFormatting transaction parameters...")
    tx_params = blockchain_adapter.format_transaction_params(blockchain_data)
    print(f"Transaction parameters: {tx_params}")
    
    # Example 2: Prepare audit data
    print("\n\n--- Example 2: Prepare audit data ---\n")
    
    audit_report = "Model passed bias testing with 95% fairness score across all demographic groups."
    audit_report_hash = hash_calculator.compute_sha256_from_bytes(audit_report.encode())
    
    audit_data = blockchain_adapter.prepare_audit_data(
        model_id=1,  # Assuming the model was registered with ID 1
        audit_type="bias",
        result="PASSED - No significant bias detected",
        score=95,
        report_hash=audit_report_hash,
        is_passed=True
    )
    
    # Validate audit data
    print("\nValidating audit data...")
    is_audit_valid = blockchain_adapter.validate_audit_data(audit_data)
    print(f"Audit data validation: {'PASSED' if is_audit_valid else 'FAILED'}")
    
    # Format audit transaction parameters
    print("\nFormatting audit transaction parameters...")
    audit_tx_params = blockchain_adapter.format_transaction_params(audit_data)
    print(f"Audit transaction parameters: {audit_tx_params}")
    
    # Example 3: List and verify models
    print("\n\n--- Example 3: Model management ---\n")
    
    print("Listing all models:")
    models = model_handler.list_models()
    for i, model in enumerate(models, 1):
        print(f"  {i}. {model}")
    
    # Verify model hash
    print("\nVerifying model hash...")
    is_verified = hash_calculator.verify_hash(model_path, model_hash, algorithm='sha256')
    print(f"Hash verification: {'PASSED' if is_verified else 'FAILED'}")
    
    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Install Hardhat and compile smart contracts: npm install && npx hardhat compile")
    print("2. Deploy contracts to local network: npx hardhat node (in separate terminal)")
    print("3. Deploy contracts: npx hardhat run scripts/deploy.js --network localhost")
    print("4. Use web3.py or ethers.js to interact with deployed contracts")
    print()


if __name__ == "__main__":
    main()
