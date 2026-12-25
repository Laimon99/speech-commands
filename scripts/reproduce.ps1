$ErrorActionPreference = "Stop"

function Invoke-CheckedUv {
    & uv @args
    if ($LASTEXITCODE -ne 0) {
        throw "uv $args failed with exit code $LASTEXITCODE"
    }
}

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    Invoke-CheckedUv sync --locked --extra dev
    Invoke-CheckedUv run --locked pytest
    Invoke-CheckedUv run --locked fdl-speech doctor
    Invoke-CheckedUv run --locked fdl-speech download
    Invoke-CheckedUv run --locked fdl-speech prepare
    Invoke-CheckedUv run --locked fdl-speech eda
    Invoke-CheckedUv run --locked fdl-speech train-all
    Invoke-CheckedUv run --locked fdl-speech leaderboard
    Invoke-CheckedUv run --locked fdl-speech repeat-best
    Invoke-CheckedUv run --locked fdl-speech robustness-ablation
    Invoke-CheckedUv run --locked fdl-speech finalize
    Invoke-CheckedUv run --locked fdl-speech report
    Write-Host "Full experiment and final frozen-test evaluation complete."
} finally {
    Pop-Location
}
