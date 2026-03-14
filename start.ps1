# ============================================================
#  AI Audit System - full startup script
#  Usage:  .\start.ps1
#  Flags:  -SkipTests   skip contract tests
#          -SkipDeploy  skip deployment (use existing addresses)
# ============================================================
param(
    [switch]$SkipTests,
    [switch]$SkipDeploy
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

# --- helpers -----------------------------------------------------------------
function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Write-OK($msg)   { Write-Host "    [OK] $msg" -ForegroundColor Green }
function Write-Fail($msg) { Write-Host "    [FAIL] $msg" -ForegroundColor Red; exit 1 }

function Wait-Port {
    param([int]$Port, [int]$TimeoutSec = 30)
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $tcp = [System.Net.Sockets.TcpClient]::new("127.0.0.1", $Port)
            $tcp.Close()
            return $true
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    return $false
}

# --- 1. compile --------------------------------------------------------------
Write-Step "Compiling contracts"
Push-Location $Root
npx hardhat build 2>&1 | Tee-Object -Variable buildOut | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Fail "Compilation failed`n$buildOut" }
Write-OK "Contracts compiled"

# --- 2. tests ----------------------------------------------------------------
if (-not $SkipTests) {
    Write-Step "Running contract tests (in-memory network)"
    npx hardhat test 2>&1 | Tee-Object -Variable testOut
    if ($LASTEXITCODE -ne 0) { Write-Fail "Tests failed" }
    Write-OK "All tests passed"
} else {
    Write-Host "    [SKIP] Tests skipped (-SkipTests)" -ForegroundColor Yellow
}

# --- 3. start hardhat node ---------------------------------------------------
Write-Step "Starting local Hardhat node (port 8545)"

$nodeProc = $null
$alreadyUp = Wait-Port -Port 8545 -TimeoutSec 1
if ($alreadyUp) {
    Write-OK "Port 8545 already open - assuming node is already running"
} else {
    $nodeProc = Start-Process powershell `
        -ArgumentList "-NoExit", "-Command", "Set-Location '$Root'; npx hardhat node" `
        -PassThru

    Write-Host "    Waiting for node to be ready..." -ForegroundColor DarkGray
    $nodeReady = Wait-Port -Port 8545 -TimeoutSec 30
    if (-not $nodeReady) {
        Write-Fail "Hardhat node did not start within 30 s"
    }
    Write-OK "Node is up (PID $($nodeProc.Id))"
}

# --- 4. deploy ---------------------------------------------------------------
if (-not $SkipDeploy) {
    Write-Step "Deploying contracts to localhost"
    npx hardhat run scripts/deploy.js --network localhost 2>&1 | Tee-Object -Variable deployOut
    if ($LASTEXITCODE -ne 0) { Write-Fail "Deployment failed`n$deployOut" }

    $addrFile = Join-Path $Root "deployed_addresses.json"
    if (Test-Path $addrFile) {
        $addrs = Get-Content $addrFile | ConvertFrom-Json
        $envFile = Join-Path $Root ".env"
        $envContent = Get-Content $envFile -Raw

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
Write-Step "Launching Streamlit app"
Write-Host "    Press Ctrl+C to stop." -ForegroundColor DarkGray
streamlit run (Join-Path $Root "frontend\app.py")

Pop-Location
