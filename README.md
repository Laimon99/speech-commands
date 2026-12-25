# Speech Commands

This project explores how a neural network recognizes short English voice commands
and where it makes mistakes. Try a recording in your browser or compare five controlled experiments.

**[Try the live demo](https://speech-commands.trail-seahorse.workers.dev/)** · [Read the findings](docs/final_report.md)

<img src="artifacts/demo/speech_commands_interface_stop.png" alt="Speech Commands Lab correctly recognizes a one-second STOP recording with 99.5% model confidence and displays the alternative predictions." width="760">

*A real, selected demonstration of a correct prediction. The confidence shown is
for this recording; overall performance is measured on the separate test set below.*

## Project in 30 seconds

- **Question:** How reliably can a small neural network recognize a spoken command,
  including when background noise makes listening harder?
- **Input:** A short recording of one English word, such as “yes”, “stop” or “go”.
- **Output:** One of ten commands, an unknown-word category, or silence.
- **Value:** A reproducible comparison that makes both successful predictions and
  model limitations visible, with a demo for exploring individual recordings.

## What this project demonstrates

- **Controlled experimentation:** five configurations compare different ways to
  represent audio, model it and introduce variation during training.
- **Reliable evaluation:** separate speakers across data splits, model selection
  using validation data, and a final test set reserved for evaluation.
- **Error analysis:** noise stress tests and playable examples explain where the
  model struggles, including confident mistakes.
- **Interactive demo:** try a sample, record a command or open a WAV file.
  Compare predictions at four noise levels. Audio stays on your device.

## Main findings

The selected model correctly classifies **93.12% of 3,081 test recordings** from
Google Speech Commands v0.01 under the project's 12-class protocol.

| Finding | Recorded result |
| --- | --- |
| Accuracy on the original test audio | **93.12%** |
| Accuracy with added background noise at 0 dB signal-to-noise ratio | **82.02%** |
| Saved model size | **3.42 MiB** |

At 0 dB, speech and added noise have equal signal power. The drop shows why a
good result on the original recordings does not guarantee the same performance
in noisy environments. The model also struggles more with words outside its
command vocabulary.

See the [recorded test metrics](artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/metrics.json)
and [noise evaluation](artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/robustness.csv).
The [final report](docs/final_report.md) covers trade-offs between recognition
quality, model size and robustness, including comparisons that did not improve
all three.

## Verification and limitations

This is an **educational research project** for isolated English words. Continuous
speech, all accents, microphones and rooms are outside the validated scope.
High model confidence can accompany a wrong answer.

The official validation and test lists keep speakers separate from training.
Background-noise recordings are divided into non-overlapping temporal regions,
and preprocessing statistics are learned from training data only. Model selection
uses validation results; the selected model is then evaluated on the frozen test
split. Its class-balanced F1 score (macro-F1) is **0.9315**, with a 95% bootstrap
confidence interval of **[0.9228, 0.9402]**.

- [Model card](docs/model_card.md): intended use, failure modes and measurement scope.
- [Data card](docs/data_card.md): dataset source and class construction.
- [Worked examples](docs/demo_guide.md): correct predictions and a confident failure.
- [CI workflow](.github/workflows/ci.yml): linting and unit/synthetic-data tests;
  full training and dataset reproduction run separately.

## How it works

Audio is converted to one second of mono sound, represented as numerical audio
features and passed to a neural network. The network returns scores for ten
commands (`yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`),
plus unknown words and silence.

The experiments progress from a simple dense network to convolutional networks
that detect sound patterns and a recurrent model that also captures their timing.
The selected configuration is **E05**, a convolutional recurrent network trained
with audio variation. Exact architectures, feature settings and comparisons live
in the [experiment protocol](docs/experiment_protocol.md) and [configurations](configs).

## Run locally

Use Python **3.12 or 3.13** and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --locked --extra dev
uv run --locked fdl-speech app
```

Open `http://localhost:8501`, record a command or upload an audio file, then select
**Analizza audio**. The interface shows the prediction, alternatives and class
probabilities, and lets you export the result as JSON. It analyzes the first
second; shorter clips are padded. Audio processing and predictions stay local.
The saved model is included, so trying the demo requires no training or full
dataset download. See the [interface guide](docs/interface_guide.md).

For the example pictured above:

```bash
uv run --locked fdl-speech infer artifacts/demo/stop_scv1-027920.wav
```

## Verify the results

| Goal | What you need |
| --- | --- |
| [Check the saved results](docs/reproducibility.md#1-quick-checks) | Included model, 13 selected clips and 3,081 recorded predictions |
| [Replay the test set](docs/reproducibility.md#2-replay-all-test-audio-with-the-saved-model) | Original audio and saved weights, with optional noise and time shifts |
| [Train from scratch](docs/reproducibility.md#3-run-the-full-experiment) | Original audio, five experiments and two additional training seeds |

The [verification record](docs/verification.md) compares expected and observed
results and explains the numerical tolerances and limits of each check.

## Documentation and repository map

| Location | Contents |
| --- | --- |
| [Browser demo](browser/README.md) | On-device inference, local build, tests and deployment |
| [Final report](docs/final_report.md) | Findings, comparisons and evaluation evidence |
| [src/fdl_speech_commands](src/fdl_speech_commands) | Data, training, evaluation, inference and interface code |
| [tests](tests) | Unit, synthetic-data and data-integrity tests |
| [artifacts](artifacts) | Selected model, figures, experiment results and demo predictions |
| [docs](docs) | Methodology, usage and reproducibility |

## Status, attribution and license

**Simone Ragusini** developed this independent project while studying for an MSc
in Data Science at the University of Milano-Bicocca. The experiments use
TensorFlow and Keras.

The [MIT License](LICENSE) covers the source code. The repository includes the
Keras model. The live demo downloads its ONNX conversion for local inference.
See the [model card](docs/model_card.md) for its intended use and limitations.
No separate license is specified for the model weights.

[Google Speech Commands v0.01](https://research.google/blog/launching-the-speech-commands-dataset/)
is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The full dataset is downloaded separately. The [demo guide](docs/demo_guide.md)
credits the included recordings and describes how they were processed.
See [CITATION.cff](CITATION.cff) for project and dataset citation details.
