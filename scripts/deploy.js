import hre from "hardhat";
import fs from "fs";
import { fileURLToPath } from "url";
import path from "path";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function main() {
  const networkName = process.env.HARDHAT_NETWORK ?? "hardhat";
  const { ethers } = await hre.network.connect();

  const [deployer] = await ethers.getSigners();
  console.log("Deploying contracts with account:", deployer.address);

  // Deploy AIModelRegistry
  const AIModelRegistry = await ethers.getContractFactory("AIModelRegistry");
  const registry = await AIModelRegistry.deploy();
  await registry.waitForDeployment();
  const registryAddress = await registry.getAddress();
  console.log("AIModelRegistry deployed to:", registryAddress);

  // Deploy ModelAudit
  const ModelAudit = await ethers.getContractFactory("ModelAudit");
  const audit = await ModelAudit.deploy();
  await audit.waitForDeployment();
  const auditAddress = await audit.getAddress();
  console.log("ModelAudit deployed to:", auditAddress);

  // Deploy InferenceStore
  const InferenceStore = await ethers.getContractFactory("InferenceStore");
  const inference = await InferenceStore.deploy();
  await inference.waitForDeployment();
  const inferenceAddress = await inference.getAddress();
  console.log("InferenceStore deployed to:", inferenceAddress);

  const addresses = {
    AIModelRegistry: registryAddress,
    ModelAudit: auditAddress,
    InferenceStore: inferenceAddress,
    deployer: deployer.address,
    network: networkName,
    timestamp: new Date().toISOString()
  };

  const outPath = path.join(__dirname, "..", "deployed_addresses.json");
  fs.writeFileSync(outPath, JSON.stringify(addresses, null, 2));
  console.log("\nAddresses written to", outPath);
}

main()
  .then(() => process.exit(0))
  .catch((error) => {
    console.error(error);
    process.exit(1);
  });
