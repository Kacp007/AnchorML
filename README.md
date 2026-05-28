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
│   ├── AIModelRegistry.sol    # Register models (now incl. provenanceHash + metadataURI)
│   ├── ModelAudit.sol         # Store audit records
│   └── InferenceStore.sol     # Store inference I/O hashes
├── backend/
│   ├── core/                  # Shared infrastructure
│   │   ├── config.py          # .env-based configuration
│   │   ├── hashing.py         # Canonical hashing (single source of truth)
│   │   └── blockchain.py      # Web3.py interactions (gas capture, event-based IDs)
│   ├── training/              # Unified, task-oriented training
│   │   ├── base.py            # BaseTrainer + TrainingResult (with provenance)
│   │   ├── registry.py        # Trainer registry
│   │   ├── service.py         # TrainingService (train + provenance + register)
│   │   ├── data.py            # Dataset loading + fingerprint
│   │   └── adapters/          # sklearn_text, hf_text_classification, hf_seq2seq, hf_causal_lm
│   ├── inference/             # Pluggable inference backends (HF / sklearn / OpenAI)
│   ├── provenance/            # schema.py + manifest.py (off-chain manifest, provenanceHash)
│   ├── verification.py        # Recompute artifact hash (local or Hub revision)
│   ├── benchmark.py           # Performance + gas + hardware benchmarks
│   ├── tampering.py           # Tampering simulator
│   ├── cli.py                 # Click-based CLI
│   ├── config.py, hash_calculator.py, blockchain_service.py  # Back-compat shims -> core
│   └── requirements.txt       # Python dependencies
├── frontend/
│   ├── app.py                 # Streamlit main entry
│   ├── components/            # Shared UI helpers + Altair charts
│   └── pages/
│       ├── 1_Dashboard.py
│       ├── 2_Train_Model.py   # Task-driven training + optional Hub push
│       ├── 3_Inference.py
│       ├── 4_Verify.py        # Inference / model-hash / artifact / tampering tabs
│       ├── 5_Benchmarks.py    # Gas + latency + scalability charts
│       └── 6_Blockchain.py    # Scrollable chain explorer
├── docs/
│   └── HASHING_SPEC.md        # Canonical hashing rules
├── manifests/                 # Off-chain provenance manifests (generated)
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

# List every available training backend (task adapters)
python cli.py list-trainers

# Train a model and register it on-chain (builds a provenance manifest)
python cli.py train --backend sklearn/LogisticRegression --dataset imdb --max-samples 2000

# Fine-tune a transformer and push it to the Hugging Face Hub
python cli.py train --backend huggingface --dataset imdb \
  --push-hub --hub-repo your-user/model-name

# Run AI inference and store on blockchain
python cli.py infer -q "Can I get a loan?"

# Verify an inference record
python cli.py verify --record-id 1 -i "Can I get a loan?" -o "The AI response text"

# List registered models / inference records
python cli.py list-models
python cli.py list-records

# Run performance benchmarks (latency + gas + hardware)
python cli.py benchmark -n 20 -o results.json
```

### Training backends

A single unified pipeline (`TrainingService`) drives every adapter, builds a
provenance manifest, and registers the result on-chain:

- `sklearn/LogisticRegression`, `sklearn/NaiveBayes`, `sklearn/SVM`,
  `sklearn/RandomForest`, `sklearn/GradientBoosting` -- TF-IDF + classifier
- `huggingface` -- transformer text classification (fine-tune)
- `huggingface/seq2seq` -- text-to-text (T5 / FLAN-T5)
- `huggingface/causal-lm` -- text generation (GPT-2 family)

"Any model" means any Hub checkpoint compatible with the chosen task; a new
modality only needs a new adapter, not a rewrite.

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
| Model | SHA-256 hash of weights file/folder | Identity verification |
| Provenance | SHA-256 of the off-chain manifest (`provenanceHash`) | Tamper-evident full provenance |
| Metadata URI | Pointer to manifest / Hub `repo@revision` (`metadataURI`) | Locate + re-verify the artifact |
| Evaluation | Accuracy (scaled x100) | Transparency |
| Author | Wallet address | Provenance |
| Timestamp | Block timestamp | Audit trail |
| Inference I/O | SHA-256 of query + SHA-256 of response | Tamper detection |

The full provenance record (metrics, environment, parameters, artifact URI)
lives off-chain under `manifests/model_<id>.json`. Only its hash and a pointer
go on-chain, keeping gas low while remaining tamper-evident. See
[docs/HASHING_SPEC.md](docs/HASHING_SPEC.md) for the canonical hashing rules.

## Smart Contracts

### AIModelRegistry

- `registerModel(name, version, modelHash, datasetHash, trainingParams, accuracy, ipfsCid, modelType, description, provenanceHash, metadataURI)`
- `getModel(modelId)` / `getModelsByOwner(address)` / `verifyModelHash(modelId, hash)`
- `deactivateModel(modelId)` / `updateModelDescription(modelId, desc)`

> Note: `getModel` now returns 14 values and the contract is compiled with
> `viaIR: true` (see `hardhat.config.js`) to stay within the EVM stack limit.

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

- **Hashing throughput** -- SHA-256 for 1 KB to 10 MB data
- **Blockchain register/store latency + gas** -- `registerModel` / `storeRecord`
  transaction time, `gasUsed`, and effective cost (gwei)
- **Blockchain read latency** -- `getRecord` call time (free, no gas)
- **Inference latency** -- AI model response time
- **End-to-end pipeline** -- inference + hash + blockchain store
- **Scalability** -- batch N records, measure total time and total gas
- **Hardware context** -- CPU, cores, RAM, GPU/VRAM, key library versions

Results render as Altair charts on the Streamlit Benchmarks page, or as JSON
via the CLI (`python cli.py benchmark -o results.json`).

## Blockchain Explorer

The Blockchain page renders a scrollable view of the actual local chain: each
block is a card linked to its parent by hash, and blocks containing audit
transactions are annotated with the decoded model / inference / audit records
they wrote.

## Configuration

Copy `.env.example` to `.env` and edit as needed. Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `RPC_URL` | `http://127.0.0.1:8545` | Hardhat node URL |
| `PRIVATE_KEY` | Hardhat account #0 | Signing key |
| `HUGGINGFACE_TOKEN` | (empty) | Gated HF models + Hub push |
| `HF_HUB_USER` | (empty) | Default Hub username for push repo ids |
| `OPENAI_API_KEY` | (empty) | Enables ChatGPT backend |
| `MODELS_DIR` | `./models` | Where trained artifacts are saved |
| `MANIFESTS_DIR` | `./manifests` | Where provenance manifests are written |

> After changing the contracts you must recompile and redeploy
> (`npx hardhat compile` then `npx hardhat run scripts/deploy.js --network
> localhost`). Redeploying to a fresh node resets all stored records.

## License

MIT
