const hre = require("hardhat");

async function main() {
  console.log("Deploying AI Audit contracts...");

  // Deploy AIModelRegistry
  const AIModelRegistry = await hre.ethers.getContractFactory("AIModelRegistry");
  const modelRegistry = await AIModelRegistry.deploy();
  await modelRegistry.waitForDeployment();
  const modelRegistryAddress = await modelRegistry.getAddress();
  
  console.log(`AIModelRegistry deployed to: ${modelRegistryAddress}`);

  // Deploy ModelAudit
  const ModelAudit = await hre.ethers.getContractFactory("ModelAudit");
  const modelAudit = await ModelAudit.deploy();
  await modelAudit.waitForDeployment();
  const modelAuditAddress = await modelAudit.getAddress();
  
  console.log(`ModelAudit deployed to: ${modelAuditAddress}`);

  console.log("\nDeployment completed!");
  console.log("\nContract Addresses:");
  console.log("-------------------");
  console.log(`AIModelRegistry: ${modelRegistryAddress}`);
  console.log(`ModelAudit: ${modelAuditAddress}`);
}

main()
  .then(() => process.exit(0))
  .catch((error) => {
    console.error(error);
    process.exit(1);
  });
