# anchor-ml

anchor-ml is an audit trail for machine-learning models, anchored on an EVM
blockchain. It is a research tool at an early (alpha) stage.

- **Models:** a trained model (scikit-learn or Hugging Face Transformers) is
  fingerprinted with SHA-256. It is described by a provenance manifest
  (dataset, parameters, metrics) and registered on chain.
- **Inferences:** each inference stores salted hashes of its query and
  answer on chain, one record per inference or many records under one Merkle
  root. The salts stay off-chain, in `record-salts/<network>/`.
- **Later checks:** anyone holding the model, the manifest, or the original
  query and answer with their salts can recompute the hashes and compare
  them with what the chain holds.

It has three parts:

| Part | What it is |
|---|---|
| Smart contracts (`contracts/`) | Four Solidity contracts: `AccessRegistry` (roles), `AIModelRegistry` (model fingerprints and provenance), `InferenceStore` (inference records and Merkle batch roots) and `ModelAudit` (audit results) |
| Python package `anchor_ml` | Training, hashing, provenance, inference, chain access (Web3.py), the `anchor-ml` command line and the measurement harness |
| Web app (`frontend/`) | A Streamlit app for training, inference, inspection and access control, with MetaMask sign-in |

The chain is a local [Anvil](https://book.getfoundry.sh/anvil/) node in
Docker, or the public Base Sepolia testnet.

## Requirements

- Windows with PowerShell (the start script is PowerShell; the Python and
  Node parts are portable);
- Node.js 22.12 or newer;
- Python 3.10 or newer;
- Docker Desktop with Docker Compose;
- the MetaMask browser extension, for the web app;
- optional: an NVIDIA GPU with CUDA, for faster Hugging Face training.

## Installation

```powershell
git clone <repository-url> anchor-ml
cd anchor-ml

npm install

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-cpu.txt      # or: requirements-gpu.txt (CUDA)

Copy-Item .env.example .env
```

The requirements files also install the `anchor_ml` package in editable
mode, which provides the `anchor-ml` command. Without it,
`python -m anchor_ml` from the repository root does the same.

## Quick start

Start Docker Desktop, then:

```powershell
.\start.ps1
```

The script:
1. compiles and tests the contracts;
2. starts Anvil on `http://127.0.0.1:8545` (chain id 1337);
3. deploys the contracts, or reuses a live deployment;
4. opens the app on `http://localhost:8501`.

`-SkipTests` and `-SkipDeploy` skip steps 1 and 3. `-Network NAME` picks
another network.

The same steps by hand:

```powershell
npm run compile
npm test
docker compose up -d anvil
npx hardhat run scripts/deploy.js --network localhost
streamlit run frontend/app.py
```

The local chain is kept in a Docker volume, so records survive restarts.
`docker compose down -v` deletes it.

## Configuration

`.env` (copied from `.env.example`) holds secrets and per-machine settings:

| Setting | Purpose |
|---|---|
| `ANCHOR_ML_NETWORK` | Default network: `localhost`, `bench` or `baseSepolia` |
| `RPC_URL`, `PRIVATE_KEY` | RPC and operator key of the local node (defaults: Anvil's) |
| `BASE_SEPOLIA_RPC_URL`, `TESTNET_PRIVATE_KEY` | RPC and signing key for Base Sepolia |
| `INITIAL_AUDITOR` | Address that gets the auditor role on deploy (default: Anvil account #1) |
| `SIWE_DOMAIN`, `SIWE_URI`, `SIWE_SESSION_MINUTES` | MetaMask sign-in |
| `TX_RECEIPT_TIMEOUT`, `FINALITY_TIMEOUT` | Seconds to wait for inclusion and finality |
| `HUGGINGFACE_TOKEN`, `HF_HUB_USER` | Gated Hub models and optional pushes to the Hub |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | The optional OpenAI inference backend |
| `MODELS_DIR` and similar `*_DIR` | Where local state is kept |

Networks are defined in `networks.json`, which Hardhat, the deploy script,
`start.ps1` and the Python package all read:

| Network | Chain id | What it is |
|---|---|---|
| `localhost` | 1337 | The app's Anvil node (Docker service `anvil`, port 8545), persistent |
| `bench` | 31337 | A second Anvil node for measurements (service `anvil-bench`, port 8546), no persistence |
| `baseSepolia` | 84532 | Base Sepolia, an OP Stack L2 testnet |

Every command picks the network the same way, first match wins:
1. the `--network` flag (or `-Network` for `start.ps1`);
2. `ANCHOR_ML_NETWORK` in the environment;
3. `ANCHOR_ML_NETWORK` in `.env`;
4. `localhost`.

Each network has its own contract addresses (`deployments/<network>.json`).
It also has its own local state: `models/`, `manifests/`, `training-params/`,
`batches/` and `benchmark-results/`, each in a `<network>/` subfolder.

## The web app

Open the app and connect MetaMask:
1. click **Connect MetaMask**;
2. switch to the app's network when asked (**Switch to anchor-ml Anvil**
   locally);
3. sign the login message.

Write actions are confirmed in MetaMask.

| Page | Who sees it | What it does |
|---|---|---|
| Dashboard | everyone | An overview of what is recorded on chain |
| Train model | auditors, admin | Train a model and register it with its manifest |
| Inference | auditors, admin | Run an inference (local model, Hugging Face Hub, OpenAI) and store its record |
| Inspect | everyone | Recompute hashes of a model, manifest or record and compare them with the chain |
| Blockchain | everyone | The chain's blocks and the app's records in them |
| Access control | admin | Grant and revoke the auditor role |

Roles come from the `AccessRegistry` contract. The deploy script gives
account #0 the admin and auditor roles and account #1 the auditor role; every
other address can only read.

To use the local node in MetaMask, add a network with RPC URL
`http://127.0.0.1:8545`, chain id `1337` and symbol `ETH`, and import one of
Anvil's public demo accounts:

| Role | Address | Private key |
|---|---|---|
| Admin | `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266` | `ac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80` |
| Auditor | `0x70997970C51812dc3A010C7d01b50e0d17dc79C8` | `59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d` |
| Read-only | `0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC` | `5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a` |

These keys are public. Use them only on the local node, never on a public
network.

## Command line

```text
anchor-ml [--network NAME] [-v] COMMAND [OPTIONS]
```

| Command | What it does |
|---|---|
| `train` | Train a model, write its manifest and register it (`--backend`, `--dataset`, `--max-samples`, `-p KEY=VALUE`) |
| `list-trainers` | The training backends and their default parameters |
| `list-models` | Models registered on chain |
| `infer` | Run an inference and store its record (`--backend huggingface\|local\|openai`) |
| `list-records` | Inference records on chain |
| `verify` | Check a stored record against the original query and answer |
| `verify-proof` | Check a record of a Merkle batch, in the app and on chain |
| `training-matrix` | Train and register a fixed set of models, one per process |
| `measure list`, `measure run` | Measurement scenarios (see below) |
| `benchmark` | Synthetic benchmark: hashing, chain calls and inference (see below) |

Examples:

```powershell
anchor-ml list-trainers
anchor-ml train --backend sklearn/LogisticRegression --max-samples 2000 --model-name text_clf
anchor-ml list-models
anchor-ml infer --backend local --local-model text_clf_v1.0.0.joblib --model-id 1 -q "A great film."
anchor-ml verify --record-id 1 -i "A great film." -o "positive"
```

`verify` and `verify-proof` find a record's salts in `record-salts/<network>/`
by the record's input hash. To check a record from another machine, pass the
salts its owner disclosed with `--input-salt` and `--output-salt` (`infer`
prints them). Without its salt file a record cannot be checked, so back the
folder up together with `batches/`.

`anchor-ml COMMAND --help` lists every option.

## Measurements

The measurements run on the `bench` node, so they never mix with the app's
data:

```powershell
npm run compile
docker compose up -d anvil-bench
npx hardhat run scripts/deploy.js --network bench

anchor-ml --network bench measure list
anchor-ml --network bench measure run tx_matrix
anchor-ml --network bench measure run sequential
anchor-ml --network bench measure run batched
anchor-ml --network bench measure run overhead
anchor-ml --network bench measure run hashing --artifact models/localhost/matrix_distilbert_s400_v1.0.0
```

| Scenario | Measures |
|---|---|
| `tx_matrix` | `registerModel` and `storeRecord`: gas, time to inclusion and to finality |
| `sequential` | Series of k `storeRecord` transactions, one after another |
| `batched` | k records under one Merkle root: root gas, gas per record, tree and proof times |
| `overhead` | One inference with no audit, with hashing, with a stored record and with an audit record |
| `hashing` | SHA-256 of files read from disk, cold (evicted from the page cache) and warm; needs no chain |

Common options of `measure run`:

| Option | Meaning |
|---|---|
| `--reps N` | Repetitions of every cell |
| `--k 1,10,100,1000` | Series or batch sizes (`sequential`, `batched`); file sizes in MiB (`hashing`) |
| `--seed S` | Reproduce the cell order and synthetic data of a run |
| `--warmup N` | Unmeasured warm-up runs |
| `--artifact PATH` | Model to measure (`overhead`, `hashing`; repeatable) |
| `--purge file\|standby` | `hashing`: how a cold read evicts files from the page cache (`standby` needs an administrator shell on Windows) |
| `--model-id N` | Use a registered model instead of registering one |
| `--no-snapshot` | On `bench`: do not reset the chain to a snapshot before every cell |
| `--dry-run` | Check the setup and estimate the cost, send nothing |
| `-y` | Do not ask before spending testnet ETH |

`overhead` measures two models from the training matrix by default. Train
them on the same network first, or pass `--artifact`:

```powershell
anchor-ml --network bench training-matrix --only S2 --only H1
```

Results are CSV files in `benchmark-results/<network>/` (not tracked). The
measurement set behind the published results is archived in
[`results/`](results/README.md), with a description of every file and column.

A restart gives `bench` a fresh, empty chain; deploy again after it:

```powershell
docker compose restart anvil-bench
npx hardhat run scripts/deploy.js --network bench
```

### Synthetic benchmark

A quick suite: SHA-256 of 1 KB to 10 MB in memory, `registerModel`,
`storeRecord`, `getRecord`, inference, and inference with a stored record.
Every call is timed as a whole. It runs on the selected network as that chain
stands, so its times are not comparable with the scenarios above:

```powershell
anchor-ml --network bench benchmark -n 20
```

It sends about 3 x N transactions and writes
`<network>_benchmark_<run>_raw.csv` and `_summary.csv` to
`benchmark-results/<network>/`.

## Base Sepolia

1. Create a new key for the testnet only and fund it with Base Sepolia ETH.
   On a public network anchor-ml refuses to sign with any of the 20 public
   Anvil and Hardhat accounts.
2. Set `BASE_SEPOLIA_RPC_URL` and `TESTNET_PRIVATE_KEY` in `.env`, and
   optionally `INITIAL_AUDITOR` (your MetaMask address).
3. Deploy, then start the app or run a measurement:

```powershell
npm run deploy:base-sepolia
.\start.ps1 -Network baseSepolia -SkipTests
anchor-ml --network baseSepolia measure run tx_matrix --dry-run
anchor-ml --network baseSepolia measure run tx_matrix
```

On Base Sepolia every write in the app is signed in MetaMask. A measurement
asks for confirmation before it sends transactions.

## Tests

```powershell
npm test                                    # contracts (Hardhat)
python -m unittest discover -s tests/python # Python package
```

## Project layout

```text
contracts/          Solidity contracts
scripts/            deploy.js, merkle-vectors.js
anchor_ml/
  core/             configuration, networks, hashing, statistics, CSV output
  chain/            contract access (BlockchainService) and wallet transactions
  anchoring/        Merkle trees and batch anchoring
  integrity/        verification and tampering simulation
  provenance/       provenance manifests
  training/         trainers and the training matrix
  inference/        inference backends
  measurement/      measurement harness and scenarios
  cli/              the anchor-ml command line
frontend/           Streamlit app
tests/contracts/    Hardhat tests
tests/python/       Python tests
networks.json       network definitions
docker-compose.yml  Anvil nodes
```

## License

MIT, see [LICENSE](LICENSE).
