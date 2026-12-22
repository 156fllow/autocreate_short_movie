# Save a Twitch VOD and its chat to video/<ID>.mp4 and video/<ID>.chat.txt
param(
    [Parameter(Mandatory)][ValidatePattern('^\d+$')][string]$VideoId,
    [string]$Quality = '1080p60',
    [string]$Cli = (Join-Path $PSScriptRoot 'tools/TwitchDownloaderCLI.exe')
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path $Cli)) {
    throw "TwitchDownloaderCLI not found: $Cli (https://github.com/lay295/TwitchDownloader/releases)"
}
$dir = Join-Path $PSScriptRoot 'video'
New-Item -ItemType Directory -Force $dir | Out-Null
$video = Join-Path $dir "$VideoId.mp4"
$chat = Join-Path $dir "$VideoId.chat.txt"

& $Cli chatdownload --id $VideoId --timestamp-format Relative --collision Overwrite -o $chat
if ($LASTEXITCODE -ne 0) { throw "Chat download failed (exit $LASTEXITCODE)" }
$ffmpeg = Join-Path $PSScriptRoot 'ffmpeg.exe'
$extra = if (Test-Path $ffmpeg) { @('--ffmpeg-path', $ffmpeg) } else { @() }
& $Cli videodownload --id $VideoId -q $Quality --collision Overwrite -o $video @extra
if ($LASTEXITCODE -ne 0) { throw "Video download failed (exit $LASTEXITCODE)" }
Write-Host "Saved: $video"
Write-Host "Next:  python pipeline_main.py `"$video`""
