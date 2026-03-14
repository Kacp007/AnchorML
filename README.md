# AI Audit System

A blockchain-backed platform for registering AI models, recording AI inference results, and verifying their integrity. Every model registration and every AI query/response pair is hashed and stored on Ethereum (local Hardhat node) so it can be independently verified at any time.

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                  Streamlit Frontend                   │
│  Dashboard · Train · Inference · Verify · Benchmarks │
└──────────────┬───────────────────────┬───────────────┘
               │                       │
┌──────────────▼───────────────────────▼───────────────┐
│                   Python Backend                      │
│  Trainer (HF / sklearn)  ·  InferenceService          │
│  BlockchainService (Web3.py)  ·  Benchmark            │
│  HashCalculator  ·  CLI (click)                       │
└──────────────┬───────────────────────────────────────┘
               │  JSON-RPC
┌──────────────▼───────────────────────────────────────┐
│              Ethereum (Hardhat Local)                  │
│  AIModelRegistry · ModelAudit · InferenceStore        │
└──────────────────────────────────────────────────────┘
```

## Project Structure

```
AI-Audit-repo/
├── contracts/
│   ├── AIModelRegistry.sol   # Register models with training provenance
│   ├── ModelAudit.sol         # Store audit records
│   └── InferenceStore.sol     # Store inference I/O hashes
├── backend/
│   ├── config.py              # .env-based configuration
│   ├── hash_calculator.py     # SHA-256 / MD5 hashing
│   ├── model_handler.py       # Download and manage model files
│   ├── blockchain_service.py  # Web3.py contract interactions
│   ├── trainer.py             # HuggingFace + scikit-learn training
│   ├── inference_service.py   # AI inference (HF / OpenAI)
│   ├── benchmark.py           # Performance benchmarks
│   ├── cli.py                 # Click-based CLI
│   └── requirements.txt       # Python dependencies
├── frontend/
│   ├── app.py                 # Streamlit main entry
│   └── pages/
│       ├── 1_Dashboard.py
│       ├── 2_Train_Model.py
│       ├── 3_Inference.py
│       ├── 4_Verify.py
│       └── 5_Benchmarks.py
├── scripts/
│   └── deploy.js              # Deploy all 3 contracts
├── test/
│   └── AIAudit.test.js        # Hardhat tests (21 tests)
├── .env.example               # Environment template
├── hardhat.config.js
└── package.json
```

## Prerequisites

- Node.js v22.12.0 (LTS) or newer
- Python 3.9+
- npm

## Quick Start

### 1. Install dependencies

```bash
# Node (smart contracts)
npm install

# Python (backend + frontend)
cd backend
pip install -r requirements.txt
cd ..
```

### 2. Compile & test contracts

```bash
npx hardhat compile
npx hardhat test
```

### 3. Start local blockchain & deploy

```bash
# Terminal 1: start Hardhat node
npx hardhat node

# Terminal 2: deploy contracts
npx hardhat run scripts/deploy.js --network localhost
```

The deploy script writes contract addresses to `deployed_addresses.json`, which the backend reads automatically.

### 4. Run the frontend

```bash
streamlit run frontend/app.py
```

### 5. Or use the CLI

```bash
cd backend

# Train a model and register on-chain
python cli.py train --backend sklearn --dataset imdb --max-samples 2000

# Run AI inference and store on blockchain
python cli.py infer -q "Can I get a loan?"

# Verify an inference record
python cli.py verify --record-id 1 -i "Can I get a loan?" -o "The AI response text"

# List registered models
python cli.py list-models

# List inference records
python cli.py list-records

# Run performance benchmarks
python cli.py benchmark -n 20 -o results.json
```

## Demo Scenario

1. User types a question in the Inference page, e.g. *"Czy mogę dostać kredyt?"*
2. The backend sends the query to a Hugging Face model (or OpenAI)
3. Both query and response are hashed with SHA-256
4. A transaction is sent to `InferenceStore.storeRecord()` with the model ID, input hash, and output hash
5. The user receives a **Record ID** they can use later to verify the response was not tampered with
6. On the Verify page, the user pastes the original query and answer; the system recalculates hashes and compares them against the blockchain record

## What Is Stored On-Chain

| Element | Stored Value | Purpose |
|---------|-------------|---------|
| Dataset | SHA-256 hash | Prove which data the model was trained on |
| Training params | JSON string + hash | Reproducibility |
| Model | SHA-256 hash of weights file | Identity verification |
| Evaluation | Accuracy (scaled x100) | Transparency |
| Author | Wallet address | Provenance |
| Timestamp | Block timestamp | Audit trail |
| Inference I/O | SHA-256 of query + SHA-256 of response | Tamper detection |

## Smart Contracts

### AIModelRegistry

- `registerModel(name, version, modelHash, datasetHash, trainingParams, accuracy, ipfsCid, modelType, description)`
- `getModel(modelId)` / `getModelsByOwner(address)` / `verifyModelHash(modelId, hash)`
- `deactivateModel(modelId)` / `updateModelDescription(modelId, desc)`

### ModelAudit

- `recordAudit(modelId, type, result, score, reportHash, isPassed)`
- `getAudit(id)` / `getAuditsByModel(modelId)` / `getAuditsByAuditor(address)`
- `updateAudit(id, result, score)` / `getAverageScore(modelId)`

### InferenceStore

- `storeRecord(modelId, inputHash, outputHash)`
- `getRecord(id)` / `getRecordsByUser(address)`
- `verifyRecord(id, inputHash, outputHash)`

## Benchmarks

The `Benchmark` class measures:

- **Hashing throughput** -- SHA-256 for 1 KB to 10 MB files
- **Blockchain store latency** -- `storeRecord` transaction time
- **Blockchain read latency** -- `getRecord` call time
- **Inference latency** -- AI model response time
- **End-to-end pipeline** -- inference + hash + blockchain store
- **Scalability** -- batch N records, measure total time growth

Run via CLI (`python cli.py benchmark`) or the Streamlit Benchmarks page.

## Configuration

Copy `.env.example` to `.env` and edit as needed. Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `RPC_URL` | `http://127.0.0.1:8545` | Hardhat node URL |
| `PRIVATE_KEY` | Hardhat account #0 | Signing key |
| `HUGGINGFACE_TOKEN` | (empty) | For gated HF models |
| `OPENAI_API_KEY` | (empty) | Enables ChatGPT backend |

## License

MIT
