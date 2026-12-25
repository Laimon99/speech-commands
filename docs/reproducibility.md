# Reproducing Speech Commands

Use a clean checkout and run commands from its root. Install uv and use Python
3.13 (the project default) or 3.12. Both interpreters use [uv.lock](../uv.lock)
in [CI](../.github/workflows/ci.yml). No API key, account or GPU is required
for the checks below. Native Windows runs TensorFlow on CPU.

See the [verification record](verification.md) for measured runtimes, the
software versions and a comparison with the original results.

## 1. Quick checks

Use this path to inspect the recorded results and try the included audio.

```bash
uv sync --locked --extra dev
uv pip check
uv run --locked fdl-speech doctor
uv run --locked ruff check .
uv run --locked pytest
uv run --locked fdl-speech smoke-test
uv run --locked fdl-speech audit
uv run --locked fdl-speech infer artifacts/demo/stop_scv1-027920.wav
```

- `doctor` reports installed versions and local data availability. Missing raw
  audio or a missing local manifest is expected here.
- The tests rebuild the manifest from the recorded inventory, compare its bytes
  and metadata, exercise the Streamlit file upload and replay 13 selected clips.
  These include confident mistakes. They are a regression sample drawn from the
  test set and cannot establish accuracy. The example predicts **stop** with
  about **99.5%** confidence.
- `smoke-test` uses synthetic inputs to check the four model architectures.
- `audit` requires a clean Git worktree. It checks files, model and YAML digests,
  model shape and size in parameters, manifest digest, speaker separation and
  disjoint background regions. It matches test IDs and labels, then recomputes
  accuracy, balanced accuracy and macro-F1 from 3,081 **saved** predictions.

## 2. Replay all test audio with the saved model

After setup, download [Speech Commands v0.01](data_card.md) from TensorFlow.
Allow space for the 1.49 GB archive, about 2.1 GB of extracted audio, the
environment and local reports. Keep both the archive and extracted directory.

```bash
uv run --locked fdl-speech download
uv run --locked fdl-speech prepare
uv run --locked fdl-speech verify-model
```

For the complete robustness comparison use this command in place of the last
line. It includes the original audio, additive noise at 20, 10 and 0 dB SNR
and shifts of +100 and −100 ms.

```bash
uv run --locked fdl-speech verify-model --robustness
```

1. The download checks archive size and SHA-256 against the [source record](../data/processed/dataset_source.json)
   before extraction. Preparation indexes WAV headers, applies the official split
   lists and constructs the 12 classes with seed 42. CSV files use LF on every OS.
   To refresh an existing header inventory use `prepare --force-inventory`.
2. Verification requires an exact match to the [manifest digest](../data/processed/manifest.metadata.json)
   and the [model and configuration digests](../configs/reference_checksums.json).
   It checks the source WAVs used for testing against the archive. If a local file
   differs, inspect your copy before replacing it with `download --force`.
3. The command uses the selected weights in inference mode. It matches predictions
   by ID, compares all 12 probabilities per example, recomputes classification
   and calibration metrics, and repeats the stratified bootstrap (seed 2026,
   10,000 resamples). The noise selection is deterministic for each example ID.
   The original robustness table contains aggregate scores only.
4. Inspect `summary.json` and `checks.csv` in `work/verification/clean/` or
   `work/verification/robustness/`. Each directory also contains predictions,
   per-class scores, a confusion matrix and calibration bins for the clean test.
   A failed comparison exits with a nonzero status. An incomplete run leaves
   the summary marked incomplete. Repeating the same mode replaces its local files.

This path never selects, trains or promotes a model. Keep the held-out results
out of hyperparameter decisions. The GitHub workflow runs the quick checks,
so it does not download the archive on every push.

## Reference files and local outputs

| Checked-in evidence | Regenerated locally |
| --- | --- |
| `data/processed/` | `work/data/processed/` |
| `artifacts/runs/` (settings, histories, metrics, predictions and examples) | `work/artifacts/runs/` (also contains training checkpoints) |
| `artifacts/models/` (selected model and configuration) | `work/artifacts/models/` |
| `artifacts/figures/` and `artifacts/tables/` | `work/artifacts/figures/` and `work/artifacts/tables/` |
| [Final report](final_report.md) and [model card](model_card.md) | `work/docs/` |

The demo and default inference command always use the reference model.
Intermediate weights are produced by training and are excluded from the
reference snapshot. Review the saved comparison in
[experiment_leaderboard.csv](../artifacts/tables/experiment_leaderboard.csv)
or rebuild it from newly trained models. Use the matching model and YAML
together when testing your own model.

## 3. Run the full experiment

Start with an empty `work/` directory. Keep an earlier run by moving it
elsewhere before starting. The download caches the original archive under
`data/downloads/` and extracts it into `data/raw/`. See the [data card](data_card.md)
for the source and license. Allow time and disk space for the full dataset,
five experiments and two additional training seeds.

After setup, run `bash scripts/reproduce.sh` or
`pwsh -File scripts/reproduce.ps1`. Both stop at the first failed command.
The individual pipeline steps follow.

```bash
uv run --locked fdl-speech download
uv run --locked fdl-speech prepare
uv run --locked fdl-speech eda
uv run --locked fdl-speech train-all
uv run --locked fdl-speech leaderboard
uv run --locked fdl-speech repeat-best
uv run --locked fdl-speech robustness-ablation
uv run --locked fdl-speech finalize
uv run --locked fdl-speech report
```

To test training separately, run
`uv run --locked fdl-speech train configs/e01_mfcc_mlp.yaml --epochs 1`
after preparing the data. Keep this diagnostic run separate from the full
experiment. Training refuses to replace a run unless explicitly given
`--overwrite`. Select the model on validation data. Run `finalize` once
after selection to evaluate on held-out data.

The training code seeds Python, NumPy and TensorFlow and requests deterministic
operations where supported. Small differences between CPU implementations are
possible. On Windows with non-ASCII paths, TensorBoard events use a temporary
directory to avoid a TensorFlow writer limitation.
