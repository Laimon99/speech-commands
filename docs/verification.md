# Verification of the saved Speech Commands model

[Commands and setup](reproducibility.md) · [Model card](model_card.md)

## What counts as a match

The reference is the [model selected on validation data](../artifacts/models/selection.json).
All comparisons are against the [saved test evaluation](../artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/).
Tolerances are absolute, with no relative allowance.

| Check | Acceptance rule |
| --- | --- |
| Original archive, manifest, Keras model and YAML | Exact SHA-256 |
| Extracted test sources and background WAVs | Byte-for-byte match to the archive |
| IDs, target and predicted classes, correctness and confusion matrix | Exact, independent of CSV row order |
| Class probabilities and maximum confidence | Maximum difference ≤ 0.0001 |
| Classification scores, per-class results, bootstrap bounds and robustness scores | Difference ≤ 10⁻¹⁰ |
| Expected calibration error (15 bins) | Difference ≤ 0.00001 |

A change in a single predicted class fails verification even if aggregate scores
stay the same. Probability tolerances account for floating-point evaluation and
decimal rounding in the saved CSV. Resampling uses the manifest order, 10,000
stratified draws and seed 2026. The noise and shift comparisons use the saved
aggregate accuracy and macro-F1 because the original run stored no per-example
predictions for those conditions.

## Scope

The 13 included clips belong to the test set. Six are confident mistakes, six
are low-confidence successes and one is a correctly recognized “stop”. Matching
the model's original responses includes reproducing its errors.

The original [training environment](../artifacts/runs/e05_logmel_crnn_aug/environment.json)
used Python 3.13.13, TensorFlow 2.21.0 and Keras 3.15.1. The checks here concern
the saved model only. Training, selection, the extra seeds, the validation
ablation and the original latency benchmark were not repeated. The
[full experiment](reproducibility.md#3-run-the-full-experiment) remains a
separate procedure. No new recordings or speakers were collected.
