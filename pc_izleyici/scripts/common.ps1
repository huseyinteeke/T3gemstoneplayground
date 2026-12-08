# Shared helpers for the O1 viewer scripts. Works in Windows PowerShell 5.1 and PowerShell 7.
# Keep this file ASCII-only (PowerShell 5.1 reads BOM-less scripts as ANSI).

$script:PortableDir = Join-Path $env:LOCALAPPDATA "o1-viewer\ffmpeg"
$script:PortableUrl = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"

function Find-Tool([string]$name) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $dirs = @(
        (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"),
        "C:\ProgramData\chocolatey\bin",
        (Join-Path $env:USERPROFILE "scoop\shims"),
        "C:\ffmpeg\bin"
    )
    foreach ($d in $dirs) { $p = Join-Path $d "$name.exe"; if (Test-Path $p) { return $p } }
    $roots = @((Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"),
               (Join-Path $env:ProgramFiles "WinGet\Packages"),
               $script:PortableDir)
    foreach ($r in $roots) {
        if (Test-Path $r) {
            $hit = Get-ChildItem $r -Filter "$name.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($hit) { return $hit.FullName }
        }
    }
    return $null
}

function Install-Ffmpeg([switch]$Portable) {
    if (-not $Portable -and (Get-Command winget -ErrorAction SilentlyContinue)) {
        Write-Host "Installing FFmpeg with winget (current user, no administrator rights needed) ..."
        & winget install --id Gyan.FFmpeg -e --scope user --silent --accept-source-agreements --accept-package-agreements | Out-Host
        if (Find-Tool "ffplay") { return }
        Write-Host "winget did not provide ffplay; falling back to the portable download."
    }
    Write-Host "Downloading portable FFmpeg (~100 MB) to $script:PortableDir ..."
    New-Item -ItemType Directory -Force $script:PortableDir | Out-Null
    $zip = Join-Path $env:TEMP "o1-viewer-ffmpeg.zip"
    $old = $ProgressPreference; $ProgressPreference = "SilentlyContinue"     # PS 5.1 is very slow with progress bars
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $script:PortableUrl -OutFile $zip -UseBasicParsing
        Expand-Archive -Path $zip -DestinationPath $script:PortableDir -Force
    } finally {
        $ProgressPreference = $old
        Remove-Item $zip -ErrorAction SilentlyContinue
    }
}

# Path of an FFmpeg tool; offers to install FFmpeg once if it is missing.
function Require-Tool([string]$name, [switch]$NoPrompt) {
    $p = Find-Tool $name
    if ($p) { return $p }
    Write-Host "$name (FFmpeg) is not installed."
    $ans = if ($NoPrompt) { "y" } else { Read-Host "Install FFmpeg now? [Y/n]" }
    if ($ans -match "^(|y|yes)$") { Install-Ffmpeg; $p = Find-Tool $name }
    if (-not $p) { throw "$name not available. Install FFmpeg manually (https://www.gyan.dev/ffmpeg/builds/) and re-run." }
    return $p
}

function Test-FirewallRule {
    $r = Get-NetFirewallRule -DisplayName "O1 video" -ErrorAction SilentlyContinue
    return [bool]($r | Where-Object { $_.Enabled -eq "True" })
}

# Offers once to add the inbound UDP rule (opens an administrator prompt).
function Ensure-FirewallRule([string]$scriptDir) {
    if (Test-FirewallRule) { return }
    Write-Host "Windows Firewall will block the board's video until UDP 5000-5001 is allowed (one-time, needs administrator)."
    $ans = Read-Host "Add the firewall rule now? [Y/n]"
    if ($ans -notmatch "^(|y|yes)$") { Write-Host "Skipped. Run setup_firewall.cmd later if no picture arrives."; return }
    $fw = Join-Path $scriptDir "setup_firewall.ps1"
    try {
        Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$fw`""
    } catch { Write-Host "Administrator prompt was cancelled." }
    if (Test-FirewallRule) { Write-Host "Firewall rule added." } else { Write-Host "Firewall rule NOT added." }
}

# Quote arguments for Start-Process / ProcessStartInfo (they are joined with spaces).
function Join-Args([string[]]$a) {
    ($a | ForEach-Object { if ($_ -match '[\s&"]' -and $_ -notmatch '^".*"$') { '"' + $_ + '"' } else { $_ } }) -join " "
}
