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

// networks.json is the single network definition shared with the Python
// backend (anchor_ml/core/networks.py), so adding a chain means one entry there.
// Public networks use configVariable(), which is resolved lazily: local work
// needs none of their settings. Values come from the environment / .env or
// from the Hardhat keystore: `npx hardhat keystore set TESTNET_PRIVATE_KEY`.
const NETWORKS_FILE = fileURLToPath(new URL("networks.json", import.meta.url));
const NETWORK_DEFS = JSON.parse(fs.readFileSync(NETWORKS_FILE, "utf8")).networks;

function hardhatNetwork(def) {
  if (!def.is_public) {
    // The dev node: an unset RPC URL falls back to the default, and Hardhat's
    // built-in unlocked accounts sign (the node is Anvil).
    return {
      type: "http",
      chainId: def.chain_id,
      url: process.env[def.rpc_env] || def.default_rpc_url
    };
  }
  return {
    type: "http",
    chainType: def.hardhat_chain_type,
    chainId: def.chain_id,
    url: configVariable(def.rpc_env),
    accounts: [configVariable("TESTNET_PRIVATE_KEY")]
  };
}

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
    tests: { mocha: "./tests/contracts" },
    cache: "./cache",
    artifacts: "./artifacts"
  },
  networks: {
    hardhat: {
      type: "edr-simulated",
      chainType: "l1",
      chainId: 1337
    },
    ...Object.fromEntries(
      Object.entries(NETWORK_DEFS).map(([name, def]) => [name, hardhatNetwork(def)])
    )
  }
});
