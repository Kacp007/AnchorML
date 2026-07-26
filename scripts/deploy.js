import hre from "hardhat";
import fs from "fs";
import { fileURLToPath } from "url";
import path from "path";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const OUT_PATH = path.join(__dirname, "..", "deployed_addresses.json");

// With a persistent node (Anvil --state) the contracts survive restarts, so we
// must NOT redeploy on every boot or we orphan all previously stored records.
// Returns true when every recorded address still has bytecode on-chain.
async function existingDeploymentIsLive(ethers) {
  if (!fs.existsSync(OUT_PATH)) return false;
  let saved;
  try {
    saved = JSON.parse(fs.readFileSync(OUT_PATH, "utf8"));
  } catch {
    return false;
  }
  const names = ["AccessRegistry", "AIModelRegistry", "ModelAudit", "InferenceStore"];
  for (const name of names) {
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
  } catch {
    return false;
  }
  return saved;
}

async function main() {
  const networkName = process.env.HARDHAT_NETWORK ?? "hardhat";
  const { ethers } = await hre.network.connect();

  // Skip deployment when live contracts already exist (unless FORCE_DEPLOY=1).
  if (process.env.FORCE_DEPLOY !== "1") {
    const live = await existingDeploymentIsLive(ethers);
    if (live) {
      console.log("Live contracts already deployed - reusing addresses:");
      console.log("  AccessRegistry: ", live.AccessRegistry);
      console.log("  AIModelRegistry:", live.AIModelRegistry);
      console.log("  ModelAudit:     ", live.ModelAudit);
      console.log("  InferenceStore: ", live.InferenceStore);
      console.log("(set FORCE_DEPLOY=1 to redeploy fresh contracts)");
      return;
    }
  }

  const [deployer, demoAuditor] = await ethers.getSigners();
  console.log("Deploying contracts with account:", deployer.address);

  // Deploy the shared role registry. Account #0 is admin+auditor, account #1
  // is the initial auditor; both can be imported into MetaMask for local tests.
  const AccessRegistry = await ethers.getContractFactory("AccessRegistry");
  const access = await AccessRegistry.deploy(deployer.address, demoAuditor.address);
  await access.waitForDeployment();
  const accessAddress = await access.getAddress();
  console.log("AccessRegistry deployed to:", accessAddress);
  console.log("Initial AUDITOR_ROLE granted to:", demoAuditor.address);

  // Deploy AIModelRegistry
  const AIModelRegistry = await ethers.getContractFactory("AIModelRegistry");
  const registry = await AIModelRegistry.deploy(accessAddress);
  await registry.waitForDeployment();
  const registryAddress = await registry.getAddress();
  console.log("AIModelRegistry deployed to:", registryAddress);

  // Deploy ModelAudit
  const ModelAudit = await ethers.getContractFactory("ModelAudit");
  const audit = await ModelAudit.deploy(accessAddress);
  await audit.waitForDeployment();
  const auditAddress = await audit.getAddress();
  console.log("ModelAudit deployed to:", auditAddress);
  // Deploy InferenceStore
  const InferenceStore = await ethers.getContractFactory("InferenceStore");
  const inference = await InferenceStore.deploy(accessAddress);
  await inference.waitForDeployment();
  const inferenceAddress = await inference.getAddress();
  console.log("InferenceStore deployed to:", inferenceAddress);

  const addresses = {
    AccessRegistry: accessAddress,
    AIModelRegistry: registryAddress,
    ModelAudit: auditAddress,
    InferenceStore: inferenceAddress,
    deployer: deployer.address,
    network: networkName,
    timestamp: new Date().toISOString()
  };

  fs.writeFileSync(OUT_PATH, JSON.stringify(addresses, null, 2));
  console.log("\nAddresses written to", OUT_PATH);
}

main()
  .then(() => process.exit(0))
  .catch((error) => {
    console.error(error);
    process.exit(1);
  });
