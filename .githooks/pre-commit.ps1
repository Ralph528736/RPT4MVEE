# Check the staged release before updating requirements and the README.
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    Write-Error "Create the project environment with python -m venv .venv"
}

Push-Location -LiteralPath $repoRoot
try {
    foreach ($script in @(
        "scripts/check_version_history.py"
        "scripts/update_requirements.py"
        "scripts/update_repo_structure.py"
    )) {
        & $python -B $script
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Commit aborted by $script."
            exit 1
        }
    }
}
finally {
    Pop-Location
}
Write-Host "RPT4MVEE pre-commit checks passed."
