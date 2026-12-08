# Demo without a board: starts the simulated board in the background and opens the viewer on it.
# Closing the viewer window also stops the simulator.
param([ValidateSet("colors", "life", "bars", "test")] [string]$Pattern = "colors", [switch]$Rtp)
. (Join-Path $PSScriptRoot "common.ps1")
$null = Require-Tool "ffmpeg"; $null = Require-Tool "ffplay"      # install once, before anything starts

$simArgs = "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $PSScriptRoot 'simulate_board.ps1')`" -Pattern $Pattern"
if ($Rtp) { $simArgs += " -Rtp" }
$sim = Start-Process powershell.exe -ArgumentList $simArgs -WindowStyle Hidden -PassThru
try {
    if ($Rtp) { & (Join-Path $PSScriptRoot "view.ps1") -SkipSetup -Rtp }
    else      { & (Join-Path $PSScriptRoot "view.ps1") -SkipSetup }
} finally {
    # stop the simulator's ffmpeg child, then its PowerShell host
    Get-CimInstance Win32_Process -Filter "ParentProcessId=$($sim.Id)" -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    if (-not $sim.HasExited) { Stop-Process -Id $sim.Id -Force -ErrorAction SilentlyContinue }
}
