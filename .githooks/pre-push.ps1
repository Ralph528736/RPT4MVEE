# Check committed versions against the remote branch tips provided by Git.
param([string]$RemoteName = "origin")

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    Write-Error "Create the project environment with python -m venv .venv"
}

$checker = Join-Path $repoRoot "scripts\check_push_version.py"
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::In.ReadToEnd() | & $python -B -X utf8 $checker "--remote-name=$RemoteName"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Push aborted."
    exit 1
}
Write-Host "RPT4MVEE pre-push checks passed."
