import hre from "hardhat";
import fs from "fs";
import { fileURLToPath } from "url";
import path from "path";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ROOT = path.join(__dirname, "..");
const DEPLOYMENTS_DIR = path.join(ROOT, "deployments");
// Legacy location, still written for the persistent local node (older
// tooling reads it). Only `localhost` uses it: the measurement node (`bench`)
// is local too, but must never share an address file with it.
const LEGACY_PATH = path.join(ROOT, "deployed_addresses.json");
const LEGACY_NETWORK = "localhost";
const CONTRACTS = ["AccessRegistry", "AIModelRegistry", "ModelAudit", "InferenceStore"];
// The network definition shared with the Python backend.
const NETWORK_DEFS = JSON.parse(fs.readFileSync(path.join(ROOT, "networks.json"), "utf8")).networks;

// Dev nodes: no balance gate, account #1 is the demo auditor.
function isLocalNetwork(networkName) {
  if (networkName === "hardhat") return true;
  const def = NETWORK_DEFS[networkName];
  return Boolean(def && !def.is_public);
}

function deploymentPath(networkName) {
  return path.join(DEPLOYMENTS_DIR, `${networkName}.json`);
}

function readSaved(networkName) {
  const candidates = [deploymentPath(networkName)];
  if (networkName === LEGACY_NETWORK) candidates.push(LEGACY_PATH);
  for (const file of candidates) {
    if (!fs.existsSync(file)) continue;
    try {
      return JSON.parse(fs.readFileSync(file, "utf8"));
    } catch {
      return null;
    }
  }
  return null;
}

// With a persistent node (Anvil --state) or a public testnet the contracts
// survive restarts, so we must NOT redeploy every time or we orphan all
// previously stored records. Returns the saved deployment when every recorded
// address still has bytecode on this chain.
async function existingDeploymentIsLive(ethers, networkName, chainId) {
  const saved = readSaved(networkName);
  if (!saved) return false;
  if (saved.chainId !== undefined && Number(saved.chainId) !== chainId) return false;
  for (const name of CONTRACTS) {
    const addr = saved[name];
    if (!addr) return false;
    const code = await ethers.provider.getCode(addr);
    if (!code || code === "0x") return false;
  }
  // A pre-integration deployment can still have bytecode at the saved
  // addresses. Verify the shared role registry and constructor wiring.
  try {
    const access = await ethers.getContractAt("AccessRegistry", saved.AccessRegistry);
    const registry = await ethers.getContractAt("AIModelRegistry", saved.AIModelRegistry);
    if ((await registry.accessRegistry()).toLowerCase() !== (await access.getAddress()).toLowerCase()) {
      return false;
    }
    // An InferenceStore deployed before batched anchoring has no batchCount():
    // it must be replaced, not reused.
    const inference = await ethers.getContractAt("InferenceStore", saved.InferenceStore);
    await inference.batchCount();
  } catch {
    return false;
  }
  return saved;
}

// Upper-bound cost of deploying all four contracts at the current max fee.
// The dependent contracts only store the registry address, so the deployer
// address stands in for it while estimating.
async function estimateDeploymentCost(ethers, deployer, initialAuditor) {
  const fees = await ethers.provider.getFeeData();
  const feePerGas = fees.maxFeePerGas ?? fees.gasPrice;
  if (feePerGas === null || feePerGas === undefined) return null;
  let gas = 0n;
  for (const name of CONTRACTS) {
    const factory = await ethers.getContractFactory(name, deployer);
    const args = name === "AccessRegistry" ? [deployer.address, initialAuditor] : [deployer.address];
    const tx = await factory.getDeployTransaction(...args);
    gas += await ethers.provider.estimateGas({ ...tx, from: deployer.address });
  }
  return { gas, cost: gas * feePerGas };
}

async function deployContract(ethers, name, args) {
  const factory = await ethers.getContractFactory(name);
  const contract = await factory.deploy(...args);
  await contract.waitForDeployment();
  const receipt = await contract.deploymentTransaction().wait();
  const address = await contract.getAddress();
  console.log(`${name} deployed to: ${address} (block ${receipt.blockNumber}, gas ${receipt.gasUsed})`);
  return { contract, address, receipt };
}

async function main() {
  // Same precedence as the Python entry points: --network, else
  // ANCHOR_ML_NETWORK (process env, then .env, loaded by hardhat.config.js
  // without overriding the env), else the in-process chain. Pass
  // `--network hardhat` for an in-process smoke run.
  const requested = hre.globalOptions?.network ?? (process.env.ANCHOR_ML_NETWORK || undefined);
  const params = requested ? { network: requested } : undefined;
  // getOrCreate() replaces the deprecated connect() in newer Hardhat 3 releases.
  const connection = hre.network.getOrCreate
    ? await hre.network.getOrCreate(params)
    : await hre.network.connect(params);
  const { ethers } = connection;
  const networkName = connection.networkName;
  const chainId = Number((await ethers.provider.getNetwork()).chainId);
  // The in-process EDR chain (no --network) is thrown away when the script
  // exits, so it is deployed to as a smoke test but never recorded.
  const inProcess = connection.networkConfig?.type === "edr-simulated";
  const isLocal = inProcess || isLocalNetwork(networkName);
  console.log(`Network: ${networkName} (chainId ${chainId})`);
  const def = NETWORK_DEFS[networkName];
  if (def && Number(def.chain_id) !== chainId) {
    throw new Error(
      `${networkName} RPC reports chainId ${chainId}, but networks.json expects ${def.chain_id}. ` +
      `Check ${def.rpc_env}.`
    );
  }

  // Skip deployment when live contracts already exist (unless FORCE_DEPLOY=1).
  if (process.env.FORCE_DEPLOY !== "1") {
    const live = await existingDeploymentIsLive(ethers, networkName, chainId);
    if (live) {
      console.log("Live contracts already deployed - reusing addresses:");
      for (const name of CONTRACTS) console.log(`  ${name.padEnd(16)} ${live[name]}`);
      console.log("(set FORCE_DEPLOY=1 to redeploy fresh contracts)");
      // Migrate a legacy deployed_addresses.json into deployments/<network>.json.
      const outPath = deploymentPath(networkName);
      if (!fs.existsSync(outPath)) {
        fs.mkdirSync(DEPLOYMENTS_DIR, { recursive: true });
        const migrated = { ...live, network: networkName, chainId, deployBlock: live.deployBlock ?? 0 };
        fs.writeFileSync(outPath, JSON.stringify(migrated, null, 2));
        console.log("Addresses recorded in", outPath);
      }
      return;
    }
  }

  const signers = await ethers.getSigners();
  const deployer = signers[0];
  // Locally account #1 is the demo auditor. A testnet has a single funded
  // key, so the deployer doubles as the initial auditor unless INITIAL_AUDITOR
  // names another address (for example a MetaMask account).
  const initialAuditor =
    process.env.INITIAL_AUDITOR || (signers[1] ? signers[1].address : deployer.address);
  console.log("Deploying contracts with account:", deployer.address);
  const balance = await ethers.provider.getBalance(deployer.address);
  console.log("Deployer balance:", ethers.formatEther(balance), "ETH");
  if (!isLocal) {
    const estimate = await estimateDeploymentCost(ethers, deployer, initialAuditor);
    if (estimate) {
      console.log(
        `Estimated deployment: ${estimate.gas} gas, up to ${ethers.formatEther(estimate.cost)} ETH`
      );
    }
    const needed = estimate ? estimate.cost : 1n;
    if (balance < needed) {
      throw new Error(
        `Deployer ${deployer.address} has ${ethers.formatEther(balance)} ETH on ${networkName}, ` +
        `below the estimated ${estimate ? ethers.formatEther(estimate.cost) : "non-zero"} ETH ` +
        `deployment cost. Fund it from a faucet first.`
      );
    }
  }

  // The deployer is admin + auditor; initialAuditor also gets AUDITOR_ROLE.
  const access = await deployContract(ethers, "AccessRegistry", [deployer.address, initialAuditor]);
  console.log("Initial AUDITOR_ROLE granted to:", initialAuditor);
  const registry = await deployContract(ethers, "AIModelRegistry", [access.address]);
  const audit = await deployContract(ethers, "ModelAudit", [access.address]);
  const inference = await deployContract(ethers, "InferenceStore", [access.address]);

  const addresses = {
    AccessRegistry: access.address,
    AIModelRegistry: registry.address,
    ModelAudit: audit.address,
    InferenceStore: inference.address,
    deployer: deployer.address,
    initialAuditor,
    network: networkName,
    chainId,
    deployBlock: Number(access.receipt.blockNumber),
    timestamp: new Date().toISOString()
  };

  if (inProcess) {
    console.log("\nIn-process chain: addresses not recorded (use --network localhost for Anvil).");
    return;
  }
  fs.mkdirSync(DEPLOYMENTS_DIR, { recursive: true });
  const outPath = deploymentPath(networkName);
  fs.writeFileSync(outPath, JSON.stringify(addresses, null, 2));
  console.log("\nAddresses written to", outPath);
  if (networkName === LEGACY_NETWORK) {
    fs.writeFileSync(LEGACY_PATH, JSON.stringify(addresses, null, 2));
    console.log("Addresses written to", LEGACY_PATH);
  }
}

main()
  .then(() => process.exit(0))
  .catch((error) => {
    console.error(error);
    process.exit(1);
  });
