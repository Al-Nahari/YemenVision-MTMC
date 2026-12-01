[CmdletBinding()]
param(
    [int]$Port = 8080,
    [string]$Serial = '',
    [string]$Package = 'com.pas.webcam',
    [string]$Activity = 'com.pas.webcam.MainActivity',
    [switch]$SkipLaunch
)

$ErrorActionPreference = 'Stop'

function Invoke-Adb([string[]]$Arguments) {
    if ($Serial) { & adb -s $Serial @Arguments } else { & adb @Arguments }
    if ($LASTEXITCODE -ne 0) { throw "ADB command failed: adb $($Arguments -join ' ')" }
}

if (-not (Get-Command adb -ErrorAction SilentlyContinue)) {
    throw 'adb.exe was not found. Install Android Platform Tools and add it to PATH.'
}

Invoke-Adb @('start-server')
$devices = if ($Serial) { @($Serial) } else {
    @(adb devices | Select-Object -Skip 1 | Where-Object { $_ -match '^([^\s]+)\s+device$' } | ForEach-Object { ($_ -split '\s+')[0] })
}
if (-not $devices -or $devices.Count -eq 0) {
    throw 'No authorized Android device found. Enable USB debugging, reconnect the phone, and accept the RSA prompt.'
}
if (-not $Serial -and $devices.Count -gt 1) {
    Write-Warning "Multiple devices found; using the first device: $($devices[0])"
    $Serial = $devices[0]
}

$adbPrefix = if ($Serial) { @('-s', $Serial) } else { @() }
& adb @adbPrefix shell pm grant $Package android.permission.CAMERA 2>$null
& adb @adbPrefix shell pm grant $Package android.permission.RECORD_AUDIO 2>$null
& adb @adbPrefix reverse "tcp:$Port" "tcp:$Port"
if ($LASTEXITCODE -ne 0) { throw "Could not create USB reverse tunnel on port $Port." }

if (-not $SkipLaunch) {
    & adb @adbPrefix shell am start -n "$Package/$Activity" | Out-Host
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Could not launch $Package/$Activity automatically. Open the camera app manually, then start its HTTP server."
    }
}

Write-Host ''
Write-Host 'Phone camera USB tunnel is ready.' -ForegroundColor Green
Write-Host "Open the camera app and press Start server if it is not already running." -ForegroundColor Yellow
Write-Host "Use this source in YemenVision: adb://$Port/video" -ForegroundColor Cyan
Write-Host "Test locally: http://127.0.0.1:$Port/video" -ForegroundColor Cyan
Write-Host 'Keep the phone unlocked, USB debugging enabled, and the camera app running.' -ForegroundColor Yellow
