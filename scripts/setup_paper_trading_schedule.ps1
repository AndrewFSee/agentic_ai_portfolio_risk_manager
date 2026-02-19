# ============================================================================
# Set Up Scheduled Paper Trading Task
# ============================================================================
# Creates a Windows Task Scheduler task that runs paper trading
# twice per week: Wednesday 5:30 PM and Friday 5:30 PM (ET).
#
# Why those times:
#   - After US market close (4 PM ET)  
#   - Allows time for final prices to settle
#   - Friday aligns with the model's W-FRI rebalance cadence
#   - Wednesday gives a mid-week check for regime shifts
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts/setup_paper_trading_schedule.ps1
#
# To remove the task:
#   schtasks /Delete /TN "PaperTrading_WeeklyRun" /F
#
# To check the task:
#   schtasks /Query /TN "PaperTrading_WeeklyRun" /FO LIST /V
# ============================================================================

$ErrorActionPreference = "Stop"

$TaskName   = "PaperTrading_WeeklyRun"
$ProjectDir = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$ScriptPath = Join-Path $ProjectDir "scripts\run_paper_trading.ps1"

Write-Host "============================================"
Write-Host "  Paper Trading Scheduler Setup"
Write-Host "============================================"
Write-Host ""
Write-Host "Project:  $ProjectDir"
Write-Host "Runner:   $ScriptPath"
Write-Host "Schedule: Wednesday & Friday at 5:30 PM"
Write-Host "Task:     $TaskName"
Write-Host ""

# Verify runner script exists
if (-not (Test-Path $ScriptPath)) {
    Write-Host "ERROR: Runner script not found at $ScriptPath" -ForegroundColor Red
    exit 1
}

# Create log directory
$LogDir = Join-Path $ProjectDir "logs\paper_trading"
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

# Remove existing task if present
try {
    $existing = schtasks /Query /TN $TaskName 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Removing existing task '$TaskName'..."
        schtasks /Delete /TN $TaskName /F | Out-Null
    }
} catch { }

# Build the action command
$Action = "powershell.exe"
$Arguments = "-ExecutionPolicy Bypass -NoProfile -WindowStyle Hidden -File `"$ScriptPath`""

# Create the scheduled task using schtasks
# Wednesday run (Day = WED)
$WedTaskName = "${TaskName}_Wed"
Write-Host "Creating Wednesday task..."
schtasks /Create `
    /TN $WedTaskName `
    /TR "$Action $Arguments" `
    /SC WEEKLY `
    /D WED `
    /ST 17:30 `
    /F | Out-Null

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to create Wednesday task" -ForegroundColor Red
    exit 1
}
Write-Host "  Wednesday 5:30 PM task created" -ForegroundColor Green

# Friday run (Day = FRI)
$FriTaskName = "${TaskName}_Fri"
Write-Host "Creating Friday task..."
schtasks /Create `
    /TN $FriTaskName `
    /TR "$Action $Arguments" `
    /SC WEEKLY `
    /D FRI `
    /ST 17:30 `
    /F | Out-Null

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to create Friday task" -ForegroundColor Red
    exit 1
}
Write-Host "  Friday 5:30 PM task created" -ForegroundColor Green

Write-Host ""
Write-Host "============================================"
Write-Host "  Setup Complete!"
Write-Host "============================================"
Write-Host ""
Write-Host "Scheduled tasks:"
Write-Host "  1. $WedTaskName - Every Wednesday at 5:30 PM"
Write-Host "  2. $FriTaskName - Every Friday at 5:30 PM"
Write-Host ""
Write-Host "Commands:"
Write-Host "  Check status:  schtasks /Query /TN `"$WedTaskName`" /FO LIST /V"
Write-Host "  Run manually:  python -m src.main paper run --force"
Write-Host "  View results:  python -m src.main paper status"
Write-Host "  View history:  python -m src.main paper history"
Write-Host "  Remove tasks:  schtasks /Delete /TN `"$WedTaskName`" /F"
Write-Host "                 schtasks /Delete /TN `"$FriTaskName`" /F"
Write-Host ""
Write-Host "Logs saved to: $LogDir"
