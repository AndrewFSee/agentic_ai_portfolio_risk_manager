# ============================================================================
# Paper Trading Scheduled Runner
# ============================================================================
# Runs the paper trading simulation, logs output, and handles errors.
#
# Usage (manual):
#   powershell -ExecutionPolicy Bypass -File scripts/run_paper_trading.ps1
#
# Designed to be called by Windows Task Scheduler twice weekly.
# ============================================================================

$ErrorActionPreference = "Stop"

# --- Configuration ---
$ProjectDir  = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$LogDir      = Join-Path $ProjectDir "logs\paper_trading"
$Timestamp   = Get-Date -Format "yyyy-MM-dd_HHmmss"
$LogFile     = Join-Path $LogDir "paper_trading_$Timestamp.log"
$CondaBase   = "$env:USERPROFILE\anaconda3"

# Create log directory
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

# --- Logging helper ---
function Write-Log {
    param([string]$Message)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $Message"
    Write-Output $line
    Add-Content -Path $LogFile -Value $line
}

Write-Log "=========================================="
Write-Log "Paper Trading Run Starting"
Write-Log "=========================================="
Write-Log "Project: $ProjectDir"
Write-Log "Log:     $LogFile"

# --- Activate conda ---
try {
    $condaHook = Join-Path $CondaBase "shell\condabin\conda-hook.ps1"
    if (Test-Path $condaHook) {
        & $condaHook
        conda activate base 2>&1 | Out-Null
        Write-Log "Conda activated (base)"
    } else {
        # Fallback: add conda python to PATH
        $env:PATH = "$CondaBase;$CondaBase\Scripts;$CondaBase\Library\bin;$env:PATH"
        Write-Log "Conda not found at hook, using PATH fallback"
    }
} catch {
    Write-Log "WARNING: Conda activation failed: $_"
}

# --- Run paper trading ---
Set-Location $ProjectDir

try {
    Write-Log "Running: python -m src.main paper run --force"
    $output = & python -m src.main paper run --force 2>&1
    $exitCode = $LASTEXITCODE

    # Log all output
    foreach ($line in $output) {
        Add-Content -Path $LogFile -Value $line
    }

    if ($exitCode -eq 0) {
        Write-Log "Paper trading completed successfully (exit code 0)"
    } else {
        Write-Log "ERROR: Paper trading exited with code $exitCode"
    }

    # Print summary lines to console
    $output | Select-String -Pattern "Model|Benchmark|LLM|RESULTS|complete" | ForEach-Object {
        Write-Output $_.Line
    }

} catch {
    Write-Log "FATAL ERROR: $_"
    Write-Log $_.ScriptStackTrace
    exit 1
}

# --- Cleanup old logs (keep last 30) ---
$oldLogs = Get-ChildItem $LogDir -Filter "paper_trading_*.log" |
    Sort-Object LastWriteTime -Descending |
    Select-Object -Skip 30
foreach ($old in $oldLogs) {
    Remove-Item $old.FullName -Force
    Write-Log "Cleaned up old log: $($old.Name)"
}

# --- Show tracker report if available ---
$reportPath = Join-Path $ProjectDir "data\paper_trading\tracker_report.txt"
if (Test-Path $reportPath) {
    Write-Log ""
    Write-Log "--- Performance Tracker Report ---"
    $reportContent = Get-Content $reportPath -Raw
    Add-Content -Path $LogFile -Value $reportContent

    # Check for alerts
    $alertPath = Join-Path $ProjectDir "data\paper_trading\tracker_alerts.json"
    if (Test-Path $alertPath) {
        $alertJson = Get-Content $alertPath -Raw | ConvertFrom-Json
        if ($alertJson.Count -gt 0) {
            Write-Log "ATTENTION: $($alertJson.Count) alert(s) detected!"
            foreach ($a in $alertJson) {
                Write-Log "  [$($a.severity)] $($a.category): $($a.message)"
            }
        } else {
            Write-Log "No degradation alerts."
        }
    }
}

Write-Log "=========================================="
Write-Log "Paper Trading Run Complete"
Write-Log "=========================================="
