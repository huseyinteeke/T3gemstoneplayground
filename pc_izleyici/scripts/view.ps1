# O1 stream viewer: shows the board's H.264 video (MPEG-TS or RTP over UDP) with low latency.
#   view.ps1                    live window (q / Esc closes)
#   view.ps1 -Record demo.mp4   live window + lossless recording (.mp4 or .ts), saved when the window closes
#   view.ps1 -Check             no window: report what arrives (fps, size, codec) + network diagnostics
#   view.ps1 -Rtp               board started in RTP mode
#   view.ps1 -Port 5001
param(
    [int]$Port = 5000,
    [switch]$Rtp,
    [string]$Record = "",
    [switch]$Check,
    [int]$Seconds = 5,
    [switch]$SkipSetup,               # no firewall prompt (local demo / automation)
    [string[]]$FfplayArgs = @()       # extra ffplay arguments, e.g. -FfplayArgs '-loglevel','warning'
)
$ErrorActionPreference = "Stop"        # fail fast; native tools' stderr is never redirected, so this is safe in 5.1
. (Join-Path $PSScriptRoot "common.ps1")
$mode = if ($Rtp) { "RTP" } else { "MPEG-TS" }

function Write-Sdp([int]$p) {               # RTP needs a session description; MPEG-TS does not
    $sdp = Join-Path $env:TEMP "o1_rtp_$p.sdp"
    @("v=0", "o=- 0 0 IN IP4 0.0.0.0", "s=O1", "c=IN IP4 0.0.0.0", "t=0 0",
      "m=video $p RTP/AVP 96", "a=rtpmap:96 H264/90000") | Set-Content -Path $sdp -Encoding ascii
    return $sdp
}

function Input-Args([int]$p, [int]$timeoutUs = 0) {
    if ($Rtp) { return @("-protocol_whitelist", "file,udp,rtp", "-reorder_queue_size", "0", "-i", (Write-Sdp $p)) }
    $q = "fifo_size=1000000&overrun_nonfatal=1"
    if ($timeoutUs -gt 0) { $q += "&timeout=$timeoutUs" }
    return @("-i", "udp://0.0.0.0:${p}?$q")
}

function Show-Diagnostics([int]$p) {
    Write-Host "-- diagnostics --"
    $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
           Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" }
    foreach ($ip in $ips) { Write-Host ("  PC address {0,-16} {1}" -f $ip.IPAddress, $ip.InterfaceAlias) }
    if (Test-FirewallRule) { Write-Host "  firewall rule 'O1 video': present" }
    else { Write-Host "  firewall rule 'O1 video': MISSING (run setup_firewall.cmd) - the board's packets will be dropped" }
    foreach ($b in (Get-NetUDPEndpoint -LocalPort $p -ErrorAction SilentlyContinue)) {
        $n = (Get-Process -Id $b.OwningProcess -ErrorAction SilentlyContinue).ProcessName
        Write-Host "  UDP $p is already in use by $n (pid $($b.OwningProcess)) - close it first"
    }
}

# ---------------------------------------------------------------- -Check: headless receive test
if ($Check) {
    Show-Diagnostics $Port
    $ffmpeg = Require-Tool "ffmpeg"
    Write-Host "-- listening for $mode on UDP $Port (up to $Seconds s of video; gives up after 5 s of silence) --"
    $log = Join-Path $env:TEMP "o1_check_$Port.log"
    $a = @("-hide_banner", "-nostdin", "-loglevel", "info") + (Input-Args $Port 5000000) + @("-t", "$Seconds", "-an", "-f", "null", "-")
    $t0 = Get-Date
    $p = Start-Process -FilePath $ffmpeg -ArgumentList (Join-Args $a) -NoNewWindow -PassThru -RedirectStandardError $log
    if (-not $p.WaitForExit(($Seconds + 15) * 1000)) { $p.Kill() }
    $wall = ((Get-Date) - $t0).TotalSeconds
    $text = [string](Get-Content $log -Raw)
    $fr = [regex]::Matches($text, "frame=\s*(\d+)") | Select-Object -Last 1
    $vid = [regex]::Match($text, "Video: ([^\r\n]+)")
    if ($fr -and [int]$fr.Groups[1].Value -gt 0) {
        Write-Host ("  RECEIVING: {0} frames in {1:N1} s" -f [int]$fr.Groups[1].Value, $wall)
        if ($vid.Success) { Write-Host "  stream: $($vid.Groups[1].Value)" }
        exit 0
    }
    Write-Host "  NOTHING RECEIVED on UDP $Port. Is the board script running and sending to one of the addresses above?"
    if (-not $Rtp) { Write-Host "  If the board uses RTP, add -Rtp." }
    exit 1
}

# ---------------------------------------------------------------- live viewer
$ffplay = Require-Tool "ffplay"
if (-not $SkipSetup) { Ensure-FirewallRule $PSScriptRoot }
Write-Host "Waiting for $mode video on UDP $Port ... (start the board script now; picture appears within ~1 s)"

# No input buffering or probing delay, drop late frames, external clock. loglevel fatal hides the harmless
# "non-existing PPS" messages printed until the first keyframe after joining a running stream.
$low = @("-hide_banner", "-loglevel", "fatal", "-fflags", "nobuffer", "-flags", "low_delay", "-framedrop",
         "-sync", "ext", "-an", "-probesize", "32768", "-analyzeduration", "0")

if (-not $Record) {
    & $ffplay @low -window_title "O1 - UDP $Port ($mode)" @FfplayArgs @(Input-Args $Port)
    exit 0
}

# View + record: ffmpeg owns the board port, copies the stream unchanged into a .ts file and relays it to a
# local port that ffplay shows (only one program can bind the board port).
$ffmpeg = Require-Tool "ffmpeg"
if ($Record -eq "auto") {                           # record.cmd: timestamped file in <package>\recordings
    $dir = Join-Path (Split-Path $PSScriptRoot) "recordings"
    New-Item -ItemType Directory -Force $dir | Out-Null
    $Record = Join-Path $dir ("o1_{0:yyyyMMdd_HHmmss}.mp4" -f (Get-Date))
}
if (-not [IO.Path]::IsPathRooted($Record)) { $Record = Join-Path (Get-Location) $Record }
$out = [IO.Path]::GetFullPath($Record)
$ts = if ($out -match "\.ts$") { $out } else { [IO.Path]::ChangeExtension($out, ".ts") }
$relay = $Port + 10
$tee = "[f=mpegts]" + ($ts -replace "\\", "/") + "|[f=mpegts]udp://127.0.0.1:${relay}?pkt_size=1316"
$a = @("-hide_banner", "-loglevel", "fatal", "-probesize", "2000000", "-analyzeduration", "1500000") +
     (Input-Args $Port) + @("-map", "0:v", "-c", "copy", "-f", "tee", "`"$tee`"")
$psi = New-Object Diagnostics.ProcessStartInfo($ffmpeg, (Join-Args $a))
$psi.UseShellExecute = $false
$psi.RedirectStandardInput = $true                  # stop with "q" so the file is flushed properly
$rec = [Diagnostics.Process]::Start($psi)
Write-Host "Recording to $ts (no re-encoding). Close the viewer window to stop."
try {
    & $ffplay @low -window_title "O1 - UDP $Port ($mode) - RECORDING" @FfplayArgs `
        -i "udp://127.0.0.1:${relay}?fifo_size=1000000&overrun_nonfatal=1"
} finally {
    if (-not $rec.HasExited) {
        $rec.StandardInput.Write("q"); $rec.StandardInput.Flush()
        if (-not $rec.WaitForExit(5000)) { $rec.Kill(); $rec.WaitForExit() }
    }
}
if ($out -ne $ts -and (Test-Path $ts) -and (Get-Item $ts).Length -gt 0) {
    & $ffmpeg -hide_banner -loglevel error -y -i $ts -c copy -movflags +faststart $out
    if ($LASTEXITCODE -eq 0) { Remove-Item $ts; Write-Host "Saved $out" } else { Write-Host "Remux failed; recording kept as $ts" }
} elseif (Test-Path $ts) { Write-Host "Saved $ts" }
