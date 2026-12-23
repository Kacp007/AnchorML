# anchor-ml measurement results

Raw and summarised measurements of anchor-ml, a prototype that anchors AI
model fingerprints and inference records on an EVM chain. All runs were made
on 2026-12-23 with commit `a9ff187` of this repository. The measurement code
is `anchor_ml/measurement/`, and the commands that reproduce every file are at
the end of this document.

## Environment

| | |
|---|---|
| Host | Intel Core i5-12400F (6 cores, 12 threads), 32 GB RAM, Patriot P300 NVMe SSD (2 TB), NVIDIA RTX 3070 8 GB |
| OS | Windows 11 (build 26300), Python 3.13.5 |
| ML libraries | torch 2.6.0+cu124, transformers 5.3.0, scikit-learn 1.6.1, datasets 4.7.0 |
| Local chains | Anvil 1.7.1 in Docker, automine (one block per transaction). `localhost`: chain id 1337, the app's node. `bench`: chain id 31337, a separate node restarted and redeployed before every run |
| Public chain | Base Sepolia (OP Stack L2, chain id 84532), client `reth/v2.8.1 … base/v1.7.0`, block time 0.2 s, reached through a hosted RPC provider |

The exact values are recorded per run in each `_run.csv`.

## Files

There is one folder per network. A file name is
`<network>_<scenario>_<run id>_<kind>.csv`. The run id is the UTC start time
(`YYYYMMDDTHHMMSSZ`), and `-1`/`-2` mark the runs of one command, one per model.

| Kind | One row per | Contents |
|---|---|---|
| `_raw.csv` | unit: a transaction, a timed pipeline or a single hash | every measured value, warm-up rows included and marked `warmup=True` |
| `_repetitions.csv` | (cell, repetition) | values measured once per repetition, e.g. a whole series or batch |
| `_summary.csv` | (cell, metric) | n, mean, sd, median, p95, min, max of every metric |
| `_run.csv` | run | run parameters (repetitions, warm-up, seed, start and end), network description and, for `hashing`, the host |

Join the files on `run_id`. A cell is one combination of `subject`, `param`
and `k`.

### Scenarios

| Folder / scenario | Run id | What it measures | Repetitions |
|---|---|---|---|
| `bench/…tx_matrix` | 20261223T142149Z | `registerModel` and `storeRecord`: gas, cost, time to inclusion | 50 per operation |
| `baseSepolia/…tx_matrix` | 20261223T151826Z | the same on a public L2, plus time to `safe` and `finalized` | 50 per operation |
| `bench/…sequential` | 20261223T142201Z | series of k = 1, 10, 100, 1000 `storeRecord` transactions sent one after another | 10 series per k |
| `bench/…batched` | 20261223T142559Z | k = 1, 10, 100, 1000 records under one Merkle root (`storeBatchRoot`): root gas, gas per record, tree build, proof generation, proof size, off-chain and on-chain verification | 30 per k |
| `bench/…overhead` | 20261223T142923Z-1 (logistic regression), -2 (DistilBERT) | one inference with increasing audit work (variants below) | 30 |
| `bench/…hashing` | 20261223T142947Z | SHA-256 of files read from disk, cold and warm; no chain | 10 |
| `bench/…benchmark` | 20261223T143911Z | synthetic benchmark: SHA-256 in memory, chain calls timed whole, FLAN-T5 inference | 20 iterations |
| `localhost/…training_matrix` | 20261223T141831Z | 11 models trained and registered once each (rows S1–S6, S2b scikit-learn; H1–H4 Hugging Face) | 1 per row |
| `localhost/…first_version_*` | | results of the first app version (see below) | |

Each cumulative file (`<network>_<scenario>.csv`, `…_runs.csv`) would hold
the same rows as the single run above, so it is not included.

### `overhead` variants

All five variants run in each repetition on the same input and artifact, in
a shuffled order:
- **V0c**: inference after clearing the app's model cache, i.e. loading the
  model from disk (the OS file cache stays warm) plus prediction;
- **V0**: inference with the model cached;
- **V1**: V0 plus the salted SHA-256 hashes of query and answer and the salt
  file written and flushed to disk;
- **V2**: V1 plus `storeRecord`;
- **V3**: V2 plus `recordAudit`.

The repetition metrics `d_load_ms`, `d_hash_ms`, `d_store_ms` and
`d_audit_ms` are the paired differences V0c − V0, V1 − V0, V2 − V1 and
V3 − V2. The unit rows also time each step directly (`hash_ms`,
`salt_store_ms`, `store_ms`, `audit_ms`), because a difference of two
inference times cannot resolve microseconds of hashing.

### `hashing` subjects and parameters

Subjects:
- random files of 1, 10, 100, 1024, 4096 and 8192 MiB;
- the logistic-regression and random-forest models (`.joblib`, S2 and S5);
- the DistilBERT model folder (H1, 256 MiB);
- Qwen2.5-1.5B (2.9 GB).

A folder is hashed the way the app fingerprints a model: every file in a
fixed order, Hub-only files skipped.

Parameters:
- **`cold`**: the files are evicted from the page cache first (a handle
  with `FILE_FLAG_NO_BUFFERING`). A calibration before the run checks that
  eviction works; its result is in `purge_calibration`.
- **`warm`**: the files are read once first. Reads use 4 KiB chunks, as the
  app does.
- **`warm-1mib`**: warm with 1 MiB reads. This is not the app's setting; it
  shows the cost of 4 KiB chunking.

`digest` in the raw rows must be the same for every repetition of a subject.

## Columns

Summary:
- `run_id`, `scenario`, `subject`, `param`, `k`: the cell;
- `level`:
  - `unit`: one value per raw row;
  - `repetition`: one value per repetition;
  - `drift`: the OLS slope of `inclusion_ms` on `stored_records` in ms per
    1,000 stored records, with its standard error in `sd`;
- `metric`, `unit`, `n`;
- `mean`, `sd` (sample SD), `median`, `p95` (linear interpolation), `min`,
  `max`;
- `note`.

Transaction rows (`_raw.csv` of `tx_matrix`, `sequential`, `batched`):
- identification: `op`, `iteration`, `tx_hash`, `nonce`, `tx_type`,
  `status`, `submitted_at_utc`;
- block: `block_number`, `block_hash`, `block_timestamp`;
- `stored_records`: records the contract held before the transaction;
- size and cost: `calldata_bytes`, `gas_limit`, `gas_used`,
  `effective_gas_price_wei`, `execution_cost_wei`, `l1_fee_wei`,
  `l1_gas_used`, `cost_wei`, `cost_eth`;
- timing:
  - `sign_ms`: building the transaction (gas estimate, nonce, fees) and
    signing it;
  - `submit_rpc_ms`: `eth_sendRawTransaction`;
  - `inclusion_ms`: from submission to the first receipt seen;
  - `inclusion_block_s`: block timestamp minus the submission wall-clock
    time;
  - `safe_ms`, `safe_source`, `finality_ms`: from submission to the block
    being `safe` and `finalized`;
- `reorged`.

Run file:
- the run: `repetitions`, `warmup`, `seed` (reproduces the shuffled cell
  order), `started_at`, `finished_at`, `incomplete` (empty: every run here
  completed);
- the network: `network`, `chain_id`, `layer`, `stack`, `client_version`,
  `network_nodes` and its source, `avg_block_time_s`, `block_gas_limit`,
  `base_fee_gwei_start`, finality lags and semantics, `rpc_host` (without
  credentials), the sending `account`, and the polling intervals;
- `evm_snapshots`: `per_visit` on `bench`;
- `hashing` only: the host (`host_*`), `corpus_disk` and the eviction
  check.

Training matrix:
- one row per model: backend, training size, parameters;
- the on-chain registration: `model_id`, `tx_hash`, `gas_used`,
  `registration_total_ms` split into `sign_ms`, `submit_ms`, `mined_ms`;
- `training_total_ms`;
- the model, dataset and provenance hashes.

All times are in milliseconds unless the column says otherwise (`_s`, `_us`),
and all timestamps are UTC. Durations come from a monotonic clock
(`time.perf_counter`). Only `inclusion_block_s` uses the wall clock, which
was synchronised by NTP before the Base Sepolia run.

## Notes for interpretation

- **`bench` method.** Before every cell visit the node is reverted to an EVM
  snapshot, so every series starts from the same chain state. Anvil's
  inclusion time grows with the state it holds.
- **Omitted metrics.** With instant finality (Anvil), `safe_ms` and
  `finality_ms` would repeat `inclusion_ms`, so the summaries leave them out.
  With snapshots, `inclusion_block_s` has no valid block clock, so it is left
  out too. The raw rows keep the columns. On Anvil `avg_block_time_s` is
  empty: with automine the gap between blocks is idle time, not a block
  time.
- **Gas is the comparable quantity.** `cost_eth` on Anvil and on a testnet
  reflects arbitrary gas prices. Gas units, `calldata_bytes` and
  `l1_fee_wei` carry over to other networks.
- **Cold storage.** The first write of a kind to a fresh contract pays for
  zero-to-nonzero storage slots (+34,200 gas, for `registerModel` and for
  `storeRecord` alike). It shows
  in training-matrix row S1, which is the first registration on the chain,
  and in the first iteration of each write in `benchmark` (its `max_gas`).
  The scenarios absorb it in their warm-up.
- **`storeRecord` gas** is 152,212 with the current contracts and 151,946
  with the contract before Merkle batching was added (commit `9a08dcb`).
  The function did not change; the bytecode did.
- **Base Sepolia timing.** `inclusion_block_s` has a resolution of about
  1 s: block timestamps are whole seconds and a block comes every 0.2 s. Use
  `inclusion_ms`. `finality_ms` has the resolution of the 4 s polling.
- **Training time.** `training_total_ms` is the whole `train()` call. It
  includes loading the dataset and base model from the local cache, and the
  Hugging Face Hub's revision checks over the network. For the
  scikit-learn rows these checks are most of the time, so the time is not
  pure training.
- **`benchmark` is a separate method.** It times each chain call as a whole
  (gas estimate, signing, sending, receipt polling), runs on whatever state
  the chain holds and has no warm-up. Its numbers are not interchangeable
  with the scenarios'. It is kept unchanged so it stays comparable with the
  first version of the app.
- **Sequential sends.** `tx_matrix` and `sequential` wait for each receipt
  before sending the next transaction, so they give a lower bound on
  throughput.

## First version of the app

- **`localhost_first_version_published.csv`** holds the results of the
  first app version as published in the author's master's thesis
  (tables 6.3–6.10). They are transcribed, because no raw data of that
  version survives. That version used a fixed gas limit and legacy gas
  pricing: five RPC calls per write instead of the current eight.
- **`localhost_first_version_comparison.csv`** sets each published value
  beside its counterpart in this data set, with the source file and metric
  of every current value.

## Reproducing

```powershell
# localhost: fresh chain, then the training matrix
docker compose up -d anvil
$env:FORCE_DEPLOY="1"; npx hardhat run scripts/deploy.js --network localhost
anchor-ml --network localhost training-matrix

# bench: before every command
docker compose restart anvil-bench
npx hardhat run scripts/deploy.js --network bench

anchor-ml --network bench measure run tx_matrix --reps 50
anchor-ml --network bench measure run sequential --reps 10 --k 1,10,100,1000
anchor-ml --network bench measure run batched --reps 30 --k 1,10,100,1000
anchor-ml --network bench measure run overhead --reps 30 `
    --artifact models/localhost/matrix_logreg_s2000_v1.0.0.joblib `
    --artifact models/localhost/matrix_distilbert_s400_v1.0.0
anchor-ml --network bench measure run hashing --reps 10 `
    --artifact models/localhost/matrix_logreg_s2000_v1.0.0.joblib `
    --artifact models/localhost/matrix_rf_s2000_v1.0.0.joblib `
    --artifact models/localhost/matrix_distilbert_s400_v1.0.0 `
    --artifact hash-corpus/models/Qwen2.5-1.5B
anchor-ml --network bench benchmark -n 20

# Base Sepolia (needs BASE_SEPOLIA_RPC_URL and a funded TESTNET_PRIVATE_KEY in .env)
anchor-ml --network baseSepolia measure run tx_matrix --reps 50 `
    --network-nodes 1 --network-nodes-source "single sequencer (OP Stack), 2026-12"
```

Pass a run's `seed` from its `_run.csv` with `--seed` to repeat its cell
order. The Qwen model is downloaded once with
`huggingface_hub.snapshot_download("Qwen/Qwen2.5-1.5B", local_dir="hash-corpus/models/Qwen2.5-1.5B")`.

## File format

The files are CSV (RFC 4180), UTF-8 with a byte-order mark, comma-separated,
with a dot as the decimal mark. Excel set to a comma-decimal locale turns
values such as `1.5` into dates. Import with Data > From Text/CSV and set the
locale to English (United States).
