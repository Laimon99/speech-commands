# Verification of the saved Speech Commands model

[Commands and setup](reproducibility.md) · [Model card](model_card.md)

**The frozen model reproduced all 3,081 predicted labels**, including the
212 original errors. It classified 2,869 examples correctly (93.12%). On the
same examples with 0 dB background noise, accuracy fell to 82.02%.

## Test set replay

Each row covers the same 3,081 examples. The replay used the saved weights
and the preprocessing code in revision `8177572` on 25 December 2026.

| Audio | Expected accuracy | Observed accuracy | Expected macro-F1 | Observed macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Original | 93.1191% | 93.1191% | 0.931457 | 0.931457 |
| Noise, 20 dB | 92.4700% | 92.4700% | 0.924604 | 0.924604 |
| Noise, 10 dB | 91.1068% | 91.1068% | 0.910593 | 0.910593 |
| Noise, 0 dB | 82.0188% | 82.0188% | 0.819854 | 0.819854 |
| Shift +100 ms | 92.7296% | 92.7296% | 0.927633 | 0.927633 |
| Shift −100 ms | 93.0867% | 93.0867% | 0.930956 | 0.930956 |

The [complete comparison](verification_checks.csv) includes all 34 checks
at the precision used for verification. Both replay commands passed.

| Original audio | Expected | Observed |
| --- | ---: | ---: |
| Balanced accuracy | 93.1084% | 93.1084% |
| Macro-F1, 95% bootstrap interval | [0.922840, 0.940178] | [0.922840, 0.940178] |
| Calibration error, 15 bins | 0.030329553 | 0.030329548 |
| Changed confusion matrix cells | 0 | 0 |
| Largest difference in per-class precision, recall, F1 or support | ≤ 10⁻¹⁰ | 0 |
| Largest absolute difference across 36,972 probabilities | ≤ 0.0001 | 0.00000238 |

## Data and runtime

The archive contained 64,727 WAV files. The regenerated inventory, dataset
source record, manifest and manifest metadata matched the repository byte for
byte. The manifest contains 22,246 training, 3,093 validation and 3,081 test
examples. Speakers and background regions were disjoint across splits. The
test examples use 2,824 speech recordings and 257 slices from six noise files.
All 2,830 source WAVs matched their original archive members.

The local run used Windows 11 on CPU, Python 3.13.18, TensorFlow 2.22.1,
Keras 3.15.1, NumPy 2.5.5 and pandas 3.1.2. The 47 tests, including the
Streamlit upload, passed. The audit and synthetic smoke test also passed.
The CLI example returned “stop” with 99.53% confidence.

| Command after environment setup | Elapsed on this computer |
| --- | ---: |
| `pytest` | 19 s |
| `fdl-speech download` with the verified 1.49 GB archive already cached | 115 s |
| `fdl-speech prepare` with no existing inventory | 24 s |
| `fdl-speech verify-model` | 37 s |
| `fdl-speech verify-model --robustness` including clean audio | 61 s |

Times include CLI startup and exclude network transfer. The archive and
TensorFlow wheel were fetched in chunks after interrupted downloads and
verified against the source record and lockfile. The CLI handled extraction.
The first TensorFlow startup took about three minutes on this computer.
TensorFlow reported oneDNN optimizations, which can affect floating-point
rounding. The two replay modes produced identical clean prediction files.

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
