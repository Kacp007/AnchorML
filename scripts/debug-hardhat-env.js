const fs = require("fs");
const path = require("path");

const logPath = path.join(__dirname, "..", "debug-b79f20.log");
const projectRoot = path.join(__dirname, "..");

function writeLog(obj) {
  fs.appendFileSync(logPath, JSON.stringify(obj) + "\n");
}

const cwd = process.cwd();
const nodeModulesInCwd = path.join(cwd, "node_modules");
const hardhatInCwd = path.join(cwd, "node_modules", "hardhat");
const packageJsonInCwd = path.join(cwd, "package.json");
const isProjectRoot = cwd === projectRoot;

const ts = Date.now();

// #region agent log
writeLog({
  sessionId: "b79f20",
  runId: "diagnostic",
  hypothesisId: "H1",
  location: "scripts/debug-hardhat-env.js",
  message: "CWD and project root",
  data: {
    cwd,
    projectRoot,
    isProjectRoot,
    hasPackageJsonInCwd: fs.existsSync(packageJsonInCwd),
  },
  timestamp: ts,
});
// #endregion

// #region agent log
writeLog({
  sessionId: "b79f20",
  runId: "diagnostic",
  hypothesisId: "H2",
  location: "scripts/debug-hardhat-env.js",
  message: "Local node_modules and hardhat",
  data: {
    hasNodeModulesInCwd: fs.existsSync(nodeModulesInCwd),
    hasHardhatInCwd: fs.existsSync(hardhatInCwd),
    hasHardhatInProjectRoot: fs.existsSync(path.join(projectRoot, "node_modules", "hardhat")),
  },
  timestamp: ts,
});
// #endregion

// #region agent log
writeLog({
  sessionId: "b79f20",
  runId: "diagnostic",
  hypothesisId: "H3",
  location: "scripts/debug-hardhat-env.js",
  message: "How script was invoked",
  data: {
    argv0: process.argv0,
    execPath: process.execPath,
    npmExecution: !!process.env.npm_execpath,
    npmConfigLocalPrefix: process.env.npm_config_local_prefix || "(not set)",
  },
  timestamp: ts,
});
// #endregion
