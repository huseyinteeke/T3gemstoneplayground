# One-time: allow the O1's video stream (inbound UDP 5000-5001) through Windows Firewall on all profiles.
# A direct cable to the board is usually classified as a "Public" network, so the rule must cover it.
# Needs administrator rights (setup_firewall.cmd asks for them).   Remove again:  -Remove
param([switch]$Remove)

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {                       # relaunch elevated (UAC prompt) and report the result here
    $a = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    if ($Remove) { $a += " -Remove" }
    try { Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList $a } catch { Write-Host "Administrator prompt was cancelled."; exit 1 }
    $ok = [bool](Get-NetFirewallRule -DisplayName "O1 video" -ErrorAction SilentlyContinue)
    if ($ok -ne [bool]$Remove) { Write-Host "Done." ; exit 0 } else { Write-Host "Firewall rule was not changed."; exit 1 }
}

Get-NetFirewallRule -DisplayName "O1 video" -ErrorAction SilentlyContinue | Remove-NetFirewallRule
if ($Remove) { Write-Host "Rule 'O1 video' removed."; exit 0 }

New-NetFirewallRule -DisplayName "O1 video" -Direction Inbound -Protocol UDP -LocalPort 5000-5001 `
    -Action Allow -Profile Any | Out-Null
Write-Host "Rule 'O1 video' added: inbound UDP 5000-5001, all network profiles."
