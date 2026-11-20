# Native-Windows replacement for `nohup ... &` (this machine has no WSL2).
#
# Launches a bash script as a detached, hidden process whose stdout/stderr go to a log file,
# so it survives the editor session closing.
#
#   powershell -ExecutionPolicy Bypass -File scripts/launch_background.ps1 `
#       -Script scripts/run_main.sh -Log runs/main.log
#
# Check on it with:   Get-Content runs/main.log -Tail 40
# Stop it with:       Stop-Process -Id (Get-Content runs/main.pid)

param(
    [Parameter(Mandatory = $true)][string]$Script,
    [Parameter(Mandatory = $true)][string]$Log,
    [string]$ScriptArgs = ""
)

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$bash = "C:\Program Files\Git\bin\bash.exe"
if (-not (Test-Path $bash)) {
    $cmd = Get-Command bash.exe -ErrorAction SilentlyContinue
    if ($null -eq $cmd) { throw "bash.exe not found; install Git for Windows" }
    $bash = $cmd.Source
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Log) | Out-Null
$errLog = [System.IO.Path]::ChangeExtension($Log, ".err.log")

$argLine = if ($ScriptArgs -ne "") { "$Script $ScriptArgs" } else { $Script }

$p = Start-Process -FilePath $bash -ArgumentList @("-lc", "cd '$repo' && ./$argLine") `
    -WindowStyle Hidden -RedirectStandardOutput $Log -RedirectStandardError $errLog `
    -PassThru

$pidFile = [System.IO.Path]::ChangeExtension($Log, ".pid")
Set-Content -Path $pidFile -Value $p.Id -Encoding ascii

Write-Output "launched PID $($p.Id)"
Write-Output "  stdout -> $Log"
Write-Output "  stderr -> $errLog"
Write-Output "  pid    -> $pidFile"
