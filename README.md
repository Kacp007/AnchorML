# AI-Audit

A blockchain-based system for auditing and verifying AI models. This project provides a skeleton for registering AI models on the blockchain, computing their cryptographic hashes, and storing audit records in a transparent and immutable manner.

## Project Structure

```
AI-Audit/
├── contracts/              # Solidity smart contracts
│   ├── AIModelRegistry.sol # Main contract for registering AI models
│   └── ModelAudit.sol      # Contract for storing audit records
├── backend/                # Python backend
│   ├── model_handler.py    # Download and manage AI models
│   ├── hash_calculator.py  # Compute model hashes (SHA256)
│   ├── blockchain_adapter.py # Prepare data for blockchain
│   ├── main.py            # Demo entry point
│   └── requirements.txt    # Python dependencies
├── scripts/                # Deployment scripts
│   └── deploy.js          # Deploy contracts to blockchain
├── hardhat.config.js      # Hardhat configuration
└── package.json           # Node.js dependencies
```

## Features

### Smart Contracts (Solidity)

#### AIModelRegistry
- Register AI models with metadata (name, version, type, description)
- Store SHA256 hash of model files for verification
- Track model ownership and timestamp
- Deactivate/update models (owner only)
- Query models by owner or ID
- Verify model integrity by hash

#### ModelAudit
- Record audit results for AI models
- Support multiple audit types (bias, performance, security, etc.)
- Store audit scores (0-100) and pass/fail status
- Track auditor identity and timestamp
- Calculate average audit scores
- Query audits by model or auditor

### Python Backend

#### ModelHandler
- Download models from URLs
- Save and load models from disk
- List available models
- Check model existence

#### HashCalculator
- Compute SHA256 hashes of model files
- Compute MD5 hashes (optional)
- Verify hash integrity
- Convert hashes to bytes32 format for Solidity
- Hash data from bytes or files

#### BlockchainAdapter
- Prepare model data for blockchain registration
- Prepare audit data for blockchain storage
- Validate data before sending to blockchain
- Format transaction parameters
- Handle timestamp and metadata

## Installation

### Prerequisites
- Node.js (v16 or higher)
- Python (v3.8 or higher)
- npm or yarn

### Setup Smart Contracts

```bash
# Install Node.js dependencies
npm install

# Compile smart contracts
npx hardhat compile
```

### Setup Python Backend

```bash
# Navigate to backend directory
cd backend

# Install Python dependencies
pip install -r requirements.txt
```

## Usage

### 1. Run Python Backend Demo

```bash
cd backend
python main.py
```

This will demonstrate:
- Creating a sample model
- Computing its SHA256 hash
- Preparing data for blockchain registration
- Preparing audit data
- Validating all data before blockchain submission

### 2. Deploy Smart Contracts

```bash
# Start local Hardhat network (in one terminal)
npx hardhat node

# Deploy contracts (in another terminal)
npx hardhat run scripts/deploy.js --network localhost
```

### 3. Interact with Contracts

After deployment, you can interact with the contracts using:
- Hardhat console
- Web3.py (Python)
- Ethers.js (JavaScript)
- Any Ethereum wallet or dApp

## Example Workflow

1. **Register a Model**
   ```python
   # In Python backend
   from model_handler import ModelHandler
   from hash_calculator import HashCalculator
   from blockchain_adapter import BlockchainAdapter
   
   # Load and hash model
   handler = ModelHandler()
   model_path = handler.get_model_path("my_model.h5")
   model_hash = HashCalculator.compute_sha256(model_path)
   
   # Prepare for blockchain
   adapter = BlockchainAdapter()
   data = adapter.prepare_model_data(
       model_name="ImageClassifier",
       model_version="2.0.0",
       model_hash=model_hash,
       model_type="CNN",
       description="ResNet50 for image classification"
   )
   
   # Send to blockchain (via web3.py or similar)
   # tx = contract.registerModel(*adapter.format_transaction_params(data))
   ```

2. **Record an Audit**
   ```python
   # Prepare audit data
   audit_data = adapter.prepare_audit_data(
       model_id=1,
       audit_type="bias",
       result="No significant bias detected",
       score=92,
       report_hash="0x...",
       is_passed=True
   )
   
   # Send to blockchain
   # tx = audit_contract.recordAudit(*adapter.format_transaction_params(audit_data))
   ```

3. **Verify a Model**
   ```python
   # Verify hash matches registered model
   is_valid = HashCalculator.verify_hash(model_path, expected_hash)
   
   # Or check on blockchain
   # is_valid = contract.verifyModelHash(model_id, hash)
   ```

## Smart Contract API

### AIModelRegistry

- `registerModel(name, version, hash, type, description)` - Register a new model
- `getModel(modelId)` - Get model details
- `deactivateModel(modelId)` - Deactivate a model (owner only)
- `updateModelDescription(modelId, description)` - Update description (owner only)
- `getModelsByOwner(address)` - Get all models by owner
- `verifyModelHash(modelId, hash)` - Verify model hash

### ModelAudit

- `recordAudit(modelId, type, result, score, reportHash, isPassed)` - Record an audit
- `getAudit(auditId)` - Get audit details
- `getAuditsByModel(modelId)` - Get all audits for a model
- `getAuditsByAuditor(address)` - Get all audits by auditor
- `updateAudit(auditId, result, score)` - Update audit (auditor only)
- `getAverageScore(modelId)` - Get average audit score for a model

## Security Considerations

- Model hashes are stored as SHA256 for strong cryptographic verification
- Only model owners can deactivate or update their models
- Only auditors can update their own audit records
- All actions are timestamped and logged via events
- Smart contracts use Solidity 0.8+ with built-in overflow protection

## Future Enhancements

- Integration with IPFS for storing model files and audit reports
- Support for multiple hash algorithms
- Staking mechanism for auditors
- Reputation system for models and auditors
- Automated audit triggers
- Integration with popular ML frameworks (TensorFlow, PyTorch)
- Web interface for easy interaction
- Support for federated learning model verification

## License

MIT