# One-click starter for WeChatAgent instance
# Checks/reuses optional local WeChat V4 gateway (18080), Voice (18081), Image (18082), then launches WeChatAgent.
# Set optional env vars WECHAT_GW_DIR / VOICE_SERVER_DIR / IMAGE_SERVER_DIR if you want auto-launch of helper services.
param(
    [switch]$Cli
)

$ErrorActionPreference = "Stop"
$InstDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent (Split-Path -Parent $InstDir)
$VenvPy  = Join-Path $RootDir ".venv\Scripts\python.exe"
$LogDir  = Join-Path $InstDir "data\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Test-PortUp([string]$Url) {
    try {
        $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

Write-Host "=== WeChatAgent Startup ===" -ForegroundColor Cyan

if (-not $Cli) {
    # 1. WeChat WCF V4 Gateway (18080)
    if (Test-PortUp "http://127.0.0.1:18080/api/status") {
        Write-Host "[OK] WeChat V4 Gateway (18080) already running." -ForegroundColor Green
    } elseif ($env:WECHAT_GW_DIR -and (Test-Path (Join-Path $env:WECHAT_GW_DIR "server_v4.py"))) {
        $gwPy = Join-Path $env:WECHAT_GW_DIR ".venv\Scripts\python.exe"
        if (-not (Test-Path $gwPy)) { $gwPy = "python" }
        Write-Host "[START] Launching WeChat V4 Gateway (18080)..." -ForegroundColor Yellow
        Start-Process -FilePath $gwPy -ArgumentList "server_v4.py" -WorkingDirectory $env:WECHAT_GW_DIR -WindowStyle Minimized
        Start-Sleep -Seconds 3
    } else {
        Write-Host "[INFO] WeChat V4 Gateway not running on 18080 (set WECHAT_GW_DIR or start it manually)." -ForegroundColor DarkYellow
    }

    # 2. Optional Local Voice Server (ASR + TTS on 18081)
    if (Test-PortUp "http://127.0.0.1:18081/health") {
        Write-Host "[OK] Voice Server (18081) already running." -ForegroundColor Green
    } elseif ($env:VOICE_SERVER_DIR -and (Test-Path (Join-Path $env:VOICE_SERVER_DIR "voice_server.py"))) {
        $vPy = Join-Path $env:VOICE_SERVER_DIR ".venv\Scripts\python.exe"
        if (-not (Test-Path $vPy)) { $vPy = "python" }
        Write-Host "[START] Launching Voice Server (18081)..." -ForegroundColor Yellow
        Start-Process -FilePath $vPy -ArgumentList "voice_server.py" -WorkingDirectory $env:VOICE_SERVER_DIR -WindowStyle Minimized
    }

    # 3. Optional Local Image Server (Z-Image-Turbo on 18082)
    if (Test-PortUp "http://127.0.0.1:18082/health") {
        Write-Host "[OK] Image Server (18082) already running." -ForegroundColor Green
    } elseif ($env:IMAGE_SERVER_DIR -and (Test-Path (Join-Path $env:IMAGE_SERVER_DIR "image_server.py"))) {
        $imgPy = Join-Path $env:IMAGE_SERVER_DIR ".venv\Scripts\python.exe"
        if (-not (Test-Path $imgPy)) { $imgPy = "python" }
        Write-Host "[START] Launching Image Server (18082)..." -ForegroundColor Yellow
        Start-Process -FilePath $imgPy -ArgumentList "image_server.py" -WorkingDirectory $env:IMAGE_SERVER_DIR -WindowStyle Minimized
    }
}

Set-Location $InstDir
if ($Cli) {
    Write-Host "[RUN] Starting WeChatAgent in CLI test mode..." -ForegroundColor Cyan
    & $VenvPy "run.py" "--cli"
} else {
    Write-Host "[RUN] Starting WeChatAgent..." -ForegroundColor Cyan
    & $VenvPy "run.py"
}
