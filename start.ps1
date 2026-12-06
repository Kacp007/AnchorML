# ============================================================
#  AI Audit System - full startup script
#  Usage:  .\start.ps1
#          .\start.ps1 -Network sepolia
#  Flags:  -SkipTests   skip contract tests
#          -SkipDeploy  skip deployment (use existing addresses)
#          -Network     a key of networks.json: localhost (Anvil in Docker),
#                       bench (ephemeral measurement Anvil in Docker),
#                       sepolia or baseSepolia (public testnets; see
#                       README.md). Omitted: AI_AUDIT_NETWORK from the
#                       environment, else from .env, else localhost (the same
#                       precedence as the Python entry points).
#  The network applies to this run only: the shell's AI_AUDIT_NETWORK is
#  restored on exit.
# ============================================================
param(
    [switch]$SkipTests,
    [switch]$SkipDeploy,
    [string]$Network = ""
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

# networks.json is the single network definition (shared with Hardhat and the
# Python backend), so the accepted names come from it rather than a fixed list.
if (-not $Network) { $Network = $env:AI_AUDIT_NETWORK }
$EnvFile = Join-Path $Root ".env"
if (-not $Network -and (Test-Path $EnvFile)) {
    $line = Select-String -Path $EnvFile -Pattern '^\s*AI_AUDIT_NETWORK\s*=\s*(.*?)\s*$' | Select-Object -Last 1
    if ($line) { $Network = $line.Matches[0].Groups[1].Value.Trim('"', "'") }
}
if (-not $Network) { $Network = "localhost" }
$NetworkDefs = (Get-Content (Join-Path $Root "networks.json") -Raw | ConvertFrom-Json).networks
$NetworkDef = $NetworkDefs.$Network
if ($null -eq $NetworkDef) {
    $known = ($NetworkDefs.PSObject.Properties.Name) -join ", "
    Write-Host "Unknown network '$Network'. Choose one of: $known" -ForegroundColor Red
    exit 1
}
$IsLocal = -not $NetworkDef.is_public

# --- helpers -----------------------------------------------------------------
function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Write-OK($msg)   { Write-Host "    [OK] $msg" -ForegroundColor Green }
function Write-Fail($msg) { Write-Host "    [FAIL] $msg" -ForegroundColor Red; exit 1 }

function Wait-Rpc {
    param(
        [string]$Url = "http://127.0.0.1:8545",
        [int]$TimeoutSec = 60
    )
    $body = '{"jsonrpc":"2.0","method":"eth_blockNumber","params":[],"id":1}'
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-RestMethod -Uri $Url -Method Post -ContentType "application/json" -Body $body -TimeoutSec 3
            if ($null -ne $resp.result) { return $true }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    return $false
}

$PrevNetwork = $env:AI_AUDIT_NETWORK
Push-Location $Root
try {

# --- 1. compile --------------------------------------------------------------
Write-Step "Compiling contracts"
# Native tools (npx/hardhat) can write warnings to stderr; with EAP=Stop + 2>&1
# that would abort the script on success, so relax it and rely on the exit code.
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
npx hardhat build 2>&1 | ForEach-Object { Write-Host "    $_" }
$buildExit = $LASTEXITCODE
$ErrorActionPreference = $prevEAP
if ($buildExit -ne 0) { Write-Fail "Compilation failed (exit $buildExit)" }
Write-OK "Contracts compiled"

# --- 2. tests ----------------------------------------------------------------
if (-not $SkipTests) {
    Write-Step "Running contract tests (in-memory network)"
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    npx hardhat test 2>&1 | ForEach-Object { Write-Host "    $_" }
    $testExit = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP
    if ($testExit -ne 0) { Write-Fail "Tests failed (exit $testExit)" }
    Write-OK "All tests passed"
} else {
    Write-Host "    [SKIP] Tests skipped (-SkipTests)" -ForegroundColor Yellow
}

# The Python backend and frontend pick the chain from this variable; the
# finally block below restores the shell's previous value.
$env:AI_AUDIT_NETWORK = $Network

# --- 3. start the local Anvil node (Docker) ----------------------------------
# networks.json names the compose service of each local network: `anvil`
# persists chain state to a Docker volume (--state), so registered models and
# inference records survive restarts; `anvil-bench` keeps no state.
# (Hardhat's node is in-memory only.)
if ($IsLocal) {
$Service = if ($NetworkDef.docker_service) { $NetworkDef.docker_service } else { "anvil" }
Write-Step "Starting Anvil node via Docker (service $Service, $($NetworkDef.default_rpc_url))"

# Always run `up -d` so a changed docker-compose.yml recreates the container.
# `docker compose` writes normal progress to stderr; relax EAP and use exit code.
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
docker compose up -d $Service 2>&1 | ForEach-Object { Write-Host "    $_" }
$composeExit = $LASTEXITCODE
$ErrorActionPreference = $prevEAP
if ($composeExit -ne 0) { Write-Fail "Failed to start Anvil container (exit $composeExit)" }

Write-Host "    Waiting for JSON-RPC (eth_blockNumber)…" -ForegroundColor DarkGray
$nodeReady = Wait-Rpc -Url $NetworkDef.default_rpc_url -TimeoutSec 60
if (-not $nodeReady) {
    Write-Fail "Anvil did not respond to JSON-RPC within 60 s (check: docker compose logs $Service)"
}
Write-OK "Node is up and accepting RPC (service $Service)"
} else {
    Write-Step "Using public network '$($NetworkDef.display_name)' (no local node)"
    Write-Host "    $($NetworkDef.rpc_env) and TESTNET_PRIVATE_KEY come from .env or the Hardhat keystore." -ForegroundColor DarkGray
}

# --- 4. deploy ---------------------------------------------------------------
if (-not $SkipDeploy) {
    Write-Step "Deploying contracts to $Network"
    # Hardhat may emit warnings to stderr; relax error handling and use exit code.
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    npx hardhat run scripts/deploy.js --network $Network 2>&1 | ForEach-Object { Write-Host "    $_" }
    $deployExit = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP
    if ($deployExit -ne 0) { Write-Fail "Deployment failed (exit $deployExit)" }

    # The backend reads deployments/<network>.json directly; .env only mirrors
    # the persistent local node's deployment for older tooling.
    $addrFile = Join-Path $Root "deployments\localhost.json"
    if (-not (Test-Path $addrFile)) { $addrFile = Join-Path $Root "deployed_addresses.json" }
    if ($Network -eq "localhost" -and (Test-Path $addrFile)) {
        $addrs = Get-Content $addrFile | ConvertFrom-Json
        $envFile = Join-Path $Root ".env"
        $envContent = Get-Content $envFile -Raw

        if ($envContent -match "(?m)^ACCESS_ADDRESS=.*$") {
            $envContent = $envContent -replace "(?m)^ACCESS_ADDRESS=.*$", "ACCESS_ADDRESS=$($addrs.AccessRegistry)"
        } else {
            $envContent = $envContent.TrimEnd() + "`nACCESS_ADDRESS=$($addrs.AccessRegistry)`n"
        }
        $envContent = $envContent -replace "(?m)^REGISTRY_ADDRESS=.*$",  "REGISTRY_ADDRESS=$($addrs.AIModelRegistry)"
        $envContent = $envContent -replace "(?m)^AUDIT_ADDRESS=.*$",      "AUDIT_ADDRESS=$($addrs.ModelAudit)"
        $envContent = $envContent -replace "(?m)^INFERENCE_ADDRESS=.*$",  "INFERENCE_ADDRESS=$($addrs.InferenceStore)"
        Set-Content $envFile $envContent -NoNewline
        Write-OK "Contract addresses written to .env"
    }
    Write-OK "Contracts deployed"
} else {
    Write-Host "    [SKIP] Deployment skipped (-SkipDeploy)" -ForegroundColor Yellow
}

# --- 5. launch streamlit -----------------------------------------------------
Write-Step "Launching Streamlit app (network: $Network)"
Write-Host "    Press Ctrl+C to stop." -ForegroundColor DarkGray
streamlit run (Join-Path $Root "frontend\app.py")

} finally {
    # Leave the shell as it was: later commands must not be pinned to this
    # run's network.
    if ($null -eq $PrevNetwork) {
        Remove-Item Env:AI_AUDIT_NETWORK -ErrorAction SilentlyContinue
    } else {
        $env:AI_AUDIT_NETWORK = $PrevNetwork
    }
    Pop-Location
}
