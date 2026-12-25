#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

uv sync --locked --extra dev
uv run --locked pytest
uv run --locked fdl-speech doctor
uv run --locked fdl-speech download
uv run --locked fdl-speech prepare
uv run --locked fdl-speech eda
uv run --locked fdl-speech train-all
uv run --locked fdl-speech leaderboard
uv run --locked fdl-speech repeat-best
uv run --locked fdl-speech robustness-ablation
uv run --locked fdl-speech finalize
uv run --locked fdl-speech report

echo "Full experiment and final frozen-test evaluation complete."
