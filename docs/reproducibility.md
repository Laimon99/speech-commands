# Reproducing Speech Commands

Run commands from the repository root with uv. The default interpreter is
Python 3.13. CI exercises Python 3.12 and 3.13 with the same lockfile.
On native Windows, TensorFlow runs on CPU.

## Check the recorded results

These commands work without downloading the full audio dataset or training a model.

```bash
uv sync --locked --extra dev
uv run --locked fdl-speech doctor
uv run --locked ruff check .
uv run --locked pytest
uv run --locked fdl-speech smoke-test
uv run --locked fdl-speech audit
uv run --locked fdl-speech infer artifacts/demo/stop_scv1-027920.wav
```

The audit checks the reference files, unresolved placeholders, Git status in
a checkout, split integrity, model shape and parameter count. It recomputes
accuracy, balanced accuracy and macro-F1 from the 3,081 saved predictions
after matching test IDs and labels. Run it on a clean checkout. The smoke test
builds the four architectures with synthetic inputs. The tests also compare
all 13 included clips to their saved predictions, including mistakes, and
exercise a file upload with Streamlit AppTest.

These checks do not regenerate the 3,081 predictions from raw audio. The
metadata checks cover speaker separation and non-overlapping background
segments. Preparing the dataset additionally verifies the referenced files.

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

## Run the full experiment

Start with an empty `work/` directory. Keep an earlier run by moving it
elsewhere before starting. The download caches the original archive under
`data/downloads/` and extracts it into `data/raw/`. See the [data card](data_card.md)
for the source and license. Allow time and disk space for the full dataset,
five experiments and two additional training seeds.

After setup, run `bash scripts/reproduce.sh` or
`pwsh -File scripts/reproduce.ps1`. Both stop at the first failed command.
The individual pipeline steps are:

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
