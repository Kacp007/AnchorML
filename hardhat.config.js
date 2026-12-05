import { configVariable, defineConfig } from "hardhat/config";
import hardhatToolboxMochaEthers from "@nomicfoundation/hardhat-toolbox-mocha-ethers";
import fs from "fs";
import { fileURLToPath } from "url";

// Share the repo-root .env with the Python backend. Variables already set in
// the environment win (Node's loadEnvFile does not override them).
const ENV_FILE = fileURLToPath(new URL(".env", import.meta.url));
if (fs.existsSync(ENV_FILE)) {
  process.loadEnvFile(ENV_FILE);
}

// Public testnets. configVariable() is resolved lazily, so local work needs
// none of these. Values come from the environment / .env or from the Hardhat
// keystore: `npx hardhat keystore set TESTNET_PRIVATE_KEY`.
// Network names match the Python profiles in backend/core/networks.py.
export default defineConfig({
  plugins: [hardhatToolboxMochaEthers],
  solidity: {
    version: "0.8.20",
    settings: {
      // viaIR avoids "stack too deep" now that getModel returns many fields.
      viaIR: true,
      optimizer: {
        enabled: true,
        runs: 200
      }
    }
  },
  paths: {
    sources: "./contracts",
    tests: "./test",
    cache: "./cache",
    artifacts: "./artifacts"
  },
  networks: {
    hardhat: {
      type: "edr-simulated",
      chainType: "l1",
      chainId: 1337
    },
    localhost: {
      type: "http",
      url: "http://127.0.0.1:8545"
    },
    sepolia: {
      type: "http",
      chainType: "l1",
      chainId: 11155111,
      url: configVariable("SEPOLIA_RPC_URL"),
      accounts: [configVariable("TESTNET_PRIVATE_KEY")]
    },
    baseSepolia: {
      type: "http",
      chainType: "op",
      chainId: 84532,
      url: configVariable("BASE_SEPOLIA_RPC_URL"),
      accounts: [configVariable("TESTNET_PRIVATE_KEY")]
    }
  }
});
