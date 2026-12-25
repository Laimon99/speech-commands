# Speech Commands

Keep this project usable from a clean checkout. Read the README, the relevant
guide in docs/ and the current Git diff before changing the code or its evidence.

## Reference data and experiments

- Use uv with the committed lockfile and Python 3.12 or 3.13. Preserve the
  fdl-speech CLI, fdl_speech_commands package and existing experiment IDs.
- Treat artifacts/, data/processed/ and the published report and model card as
  reference evidence. Write regenerated results under work/. Never replace the
  reference model, results or test split without an explicit request.
- Preserve speaker separation, the label order, the validation selection rule
  and the held-out test protocol. Do not select models on test results.
- Keep audio attribution, provenance and license details visible. Keep raw
  datasets, personal recordings, credentials and local runs out of Git.

## Verification and presentation

- Run uv sync --locked --extra dev, uv run --locked ruff check . and
  uv run --locked pytest. Check the CLI and Streamlit upload path after
  inference changes. Run uv run --locked fdl-speech audit on a clean checkout.
- Distinguish replaying saved results from training. State exactly what was
  tested, any warnings and any skipped steps.
- Put the outcome and a representative example first. Keep at most two primary
  links above the preview. Explain limitations and separate confidence on one
  clip from test accuracy. Keep technical instructions in the linked guides.
- Before a public release, verify links, images, descriptions, metadata, CI,
  the demo and the first screen as a visitor. Never imply a hosted demo exists
  until it is verified. Do not publish, merge or change visibility without approval.
