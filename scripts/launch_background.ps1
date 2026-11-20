# Native-Windows replacement for `nohup ... &` (this machine has no WSL2).
#
# Launches a bash script as a detached, hidden process whose stdout/stderr go to a log file,
# so it survives the editor session closing.
#
#   powershell -ExecutionPolicy Bypass -File scripts/launch_background.ps1 `
#       -Script scripts/run_main.sh -Log runs/main.log
#   powershell -ExecutionPolicy Bypass -File scripts/launch_background.ps1 `
#       -Script scripts/run_remaining.sh -Log runs/main.log -ScriptArgs "--with-secondary"
#
# Check on it with:   Get-Content runs/main.log -Tail 40
# Stop it with:       Stop-Process -Id (Get-Content runs/main.pid)
#
# NOTE on quoting: Windows PowerShell 5.1's Start-Process joins an -ArgumentList *array* with
# spaces and does NOT re-quote the elements, so an element containing spaces is silently split.
# Passing `@("-c", "./script.sh --flag")` therefore reaches bash as `-c ./script.sh --flag`,
# i.e. bash runs only `./script.sh` with `--flag` as $0 -- or worse, exits instantly with no
# output at all. The command is therefore built as ONE pre-quoted string, and the working
# directory is set with -WorkingDirectory rather than an embedded `cd`, so no path with spaces
# has to survive the round trip.

param(
    [Parameter(Mandatory = $true)][string]$Script,
    [Parameter(Mandatory = $true)][string]$Log,
    [string]$ScriptArgs = ""
)

$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$bash = "C:\Program Files\Git\bin\bash.exe"
if (-not (Test-Path $bash)) {
    $cmd = Get-Command bash.exe -ErrorAction SilentlyContinue
    if ($null -eq $cmd) { throw "bash.exe not found; install Git for Windows" }
    $bash = $cmd.Source
}

$logDir = Split-Path -Parent $Log
if ($logDir -and -not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
}
$errLog = [System.IO.Path]::ChangeExtension($Log, ".err.log")

$inner = if ($ScriptArgs -ne "") { "./$Script $ScriptArgs" } else { "./$Script" }
$argString = '-c "' + $inner + '"'

$p = Start-Process -FilePath $bash -ArgumentList $argString -WorkingDirectory $repo `
    -WindowStyle Hidden -RedirectStandardOutput $Log -RedirectStandardError $errLog `
    -PassThru

$pidFile = [System.IO.Path]::ChangeExtension($Log, ".pid")
Set-Content -Path $pidFile -Value $p.Id -Encoding ascii

Start-Sleep -Seconds 3
if ($p.HasExited) {
    Write-Output "WARNING: process $($p.Id) exited immediately with code $($p.ExitCode)"
    Write-Output "--- stderr ---"
    if (Test-Path $errLog) { Get-Content $errLog -Tail 20 }
    Write-Output "--- stdout ---"
    if (Test-Path $Log) { Get-Content $Log -Tail 20 }
} else {
    Write-Output "launched PID $($p.Id)  (still running after 3s)"
}
Write-Output "  command: $bash $argString   (cwd $repo)"
Write-Output "  stdout -> $Log"
Write-Output "  stderr -> $errLog"
Write-Output "  pid    -> $pidFile"
