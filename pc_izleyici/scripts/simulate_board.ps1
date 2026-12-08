# Stand-in for the O1: sends a synthetic stream in the board's exact format (H.264, 30 fps, keyframe every
# 30 frames, SPS/PPS in-band, MPEG-TS in 1316-byte UDP datagrams or RTP payload 96) to UDP 5000.
#   simulate_board.ps1 [-Pattern colors|life|bars|test] [-Rtp] [-Seconds N] [-TargetHost IP] [-Port 5000]
param(
    [ValidateSet("colors", "life", "bars", "test")] [string]$Pattern = "colors",
    [string]$TargetHost = "127.0.0.1",
    [int]$Port = 5000,
    [int]$Width = 1280,
    [int]$Height = 720,
    [int]$Fps = 30,
    [int]$Seconds = 0,
    [switch]$Rtp
)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
$ffmpeg = Require-Tool "ffmpeg"

$s = "${Width}x${Height}"
$src = switch ($Pattern) {
    "colors" { "gradients=s=${s}:r=${Fps}:nb_colors=6:speed=0.03:type=spiral,hue=h=t*30" }
    "life"   { "life=s=$([int]($Width/4))x$([int]($Height/4)):r=${Fps}:ratio=0.1:mold=10:life_color=#00ffcc:death_color=#ff3070:mold_color=#3050ff,scale=${s}:flags=neighbor,hue=h=t*20" }
    "bars"   { "smptehdbars=s=${s}:r=${Fps}" }
    "test"   { "testsrc2=s=${s}:r=${Fps}" }
}
# Other FFmpeg builds may lack a pattern source or drawtext: fall back instead of failing.
$filters = (& $ffmpeg -hide_banner -filters 2>$null) -join "`n"
$need = @{ colors = "gradients"; life = "life"; bars = "smptehdbars"; test = "testsrc2" }[$Pattern]
if ($filters -notmatch "\s$need\s") {
    Write-Host "This FFmpeg has no '$need' source; using the 'test' pattern."
    $Pattern = "test"; $src = "testsrc2=s=${s}:r=${Fps}"
}
$mux = if ($Rtp) { "RTP" } else { "MPEG-TS" }
$font = "C\:/Windows/Fonts/arial.ttf"
$overlay = "drawtext=fontfile='$font':text='O1 SIMULATION  $Pattern  $mux  UDP $Port':x=24:y=24:fontsize=34:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=10," +
           "drawtext=fontfile='$font':text='%{localtime\:%X}   frame %{n}':x=24:y=h-60:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8"
if ($filters -notmatch "\sdrawtext\s" -or -not (Test-Path "C:\Windows\Fonts\arial.ttf")) { $overlay = "null" }
$out = if ($Rtp) { @("-payload_type", "96", "-f", "rtp", "rtp://${TargetHost}:${Port}?pkt_size=1400") }
       else      { @("-f", "mpegts", "udp://${TargetHost}:${Port}?pkt_size=1316") }
$dur = if ($Seconds -gt 0) { @("-t", "$Seconds") } else { @() }

Write-Host "Simulated board: $Pattern ($s @ $Fps fps, H.264, $mux) -> ${TargetHost}:$Port   (Ctrl+C to stop)"
& $ffmpeg -hide_banner -loglevel error -re -f lavfi -i "$src,$overlay" @dur `
    -c:v libx264 -preset ultrafast -tune zerolatency -profile:v baseline -pix_fmt yuv420p `
    -g $Fps -keyint_min $Fps -b:v 6M -maxrate 6M -bufsize 1M @out
