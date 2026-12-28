# Speech Commands Lab

How well can a deep learning model recognize a spoken command as background noise gets louder?

The model reached **93.12% accuracy on 3,081 test examples**. When added
noise matched the speech in power, accuracy fell to **82.02%**. Try the
same experiment with your voice. The audio stays on your device.

**[Try the live demo](https://simone-ragusini.trail-seahorse.workers.dev/en/projects/speech-commands)** · [Read the technical report](docs/final_report.md)

![Speech Commands Lab showing the Stop waveform, a correct prediction with 99.53% confidence and four noise settings.](docs/images/speech-commands-lab.png)

*The model’s 99.53% confidence applies to this recording of “Stop”. Test accuracy measures how often it was right across all 3,081 examples.*

## Project in 30 seconds

- **Task.** Recognize ten English commands, distinguish other words and detect silence.
- **Experiment.** Compare five deep learning configurations across four network architectures using Google Speech Commands v0.01.
- **Try it.** Choose **Down**, play the original, then select **High (0 dB)**. Listen to the mix and watch the prediction change.

## Key results

The model classified **2,869 of 3,081** test examples correctly without added
noise. Accuracy fell by just 0.65 percentage points at 20 dB. The largest
drop came between 10 dB and 0 dB, where it lost 9.09 points.

![Test accuracy by noise level. Clean 93.12%, 20 dB 92.47%, 10 dB 91.11% and 0 dB 82.02%.](docs/images/noise-robustness.png)

Lower signal-to-noise ratios mean louder noise relative to speech. From clean
audio to 0 dB, the total drop was **11.10 percentage points**.

[Recorded test metrics](artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/metrics.json) · [Noise and timing results](artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/robustness.csv)

## When the model gets it wrong

The model was more confident about its mistake on “Down” than it was about
either correct answer.

| Spoken word | Prediction on clean audio | Confidence | Outcome |
| --- | --- | ---: | --- |
| [Stop](artifacts/demo/correct_stop_prediction.json) | Stop | 99.53% | Correct |
| [Up](artifacts/demo/correct_up_prediction.json) | Up | 34.43% | Correct |
| [Down](artifacts/demo/failure_down_as_no_prediction.json) | No | 99.88% | Incorrect |

Add the demo’s 0 dB noise mix to **Down** and the prediction switches from
**No** to **Down** with **99.29% confidence**. Noise helped on this one clip
even as it reduced accuracy across the full test set.

[Listen to the examples and inspect the predictions](docs/demo_guide.md)

## How it works

The selected model (E05) analyzes one second of mono audio at 16 kHz. A log-Mel
spectrogram shows how sound energy changes across frequencies over time.
Convolutional layers detect local patterns. A bidirectional recurrent layer
combines them across the full second.

The model scores 12 classes. Ten are commands (`yes`, `no`, `up`, `down`,
`left`, `right`, `on`, `off`, `stop`, `go`). The remaining two cover unknown
words and silence.

[Experiment protocol](docs/experiment_protocol.md) · [Model configurations](configs)

## Browser deployment

The [browser demo](browser/README.md) runs on the device’s CPU with ONNX
Runtime Web and WebAssembly. Cloudflare serves static files. You can try
the examples without microphone access, record your voice or open a WAV file.

| Check | Result |
| --- | --- |
| Keras model → ONNX model | 3.42 MiB → 1.16 MiB |
| Browser predictions matching Keras | 3,081 of 3,081, including the same 212 errors |

The sizes above refer to the model files. The browser also downloads the
runtime on first use.

## Verification and limitations

Training, validation and test speakers are separate. The validation set
determined the choice of model. On the held-out test set, its macro-F1
score was **0.9315** (95% bootstrap interval **0.9228–0.9402**). This
metric gives each class equal weight.

The project studies isolated words. It cannot transcribe continuous speech.
Adding noise to test clips gives a controlled comparison, but performance
can vary with accents, microphones and room acoustics.

[Model card](docs/model_card.md) · [Data card](docs/data_card.md) · [Verification record](docs/verification.md)

## Run locally

For the Streamlit app, use Python **3.12 or 3.13** and [uv](https://docs.astral.sh/uv/).
Run these commands from the repository root.

```bash
uv sync --locked --extra dev
uv run --locked fdl-speech app
```

Open `http://localhost:8501`, record a word or open a WAV file, then choose
**Analizza audio**. The app analyzes the first second and pads shorter clips
with silence. The saved model is included, so you can skip training and
the full dataset download.

You can also classify the **Stop** example from the command line.

```bash
uv run --locked fdl-speech infer artifacts/demo/stop_scv1-027920.wav
```

[Streamlit guide](docs/interface_guide.md) · [Run the browser demo locally](browser/README.md#run-locally)

## Reproducibility

| Goal | Scope |
| --- | --- |
| [Check the saved results](docs/reproducibility.md#1-quick-checks) | Included model, 13 selected clips and 3,081 saved predictions |
| [Replay the test set](docs/reproducibility.md#2-replay-all-test-audio-with-the-saved-model) | Original audio and saved weights, with optional noise and time shifts |
| [Train from scratch](docs/reproducibility.md#3-run-the-full-experiment) | Five experiments and two additional training seeds |

The [CI workflow](.github/workflows/ci.yml) runs linting, tests, inference
and an artifact audit on Python 3.12 and 3.13. Full dataset replay, training
and [browser checks](browser/README.md#distribution-and-verification) run separately.

## Documentation and license

[Technical report](docs/final_report.md) · [Source code](src/fdl_speech_commands) · [Tests](tests) · [Saved results](artifacts) · [All guides](docs)

**Simone Ragusini** developed this independent deep learning project while
studying for an MSc in Data Science at the University of Milano-Bicocca.

The [MIT license](LICENSE) covers the project code. The repository includes
the Keras model, and the browser downloads the converted ONNX weights.
No separate license is specified for the weights.

[Google Speech Commands v0.01](https://research.google/blog/launching-the-speech-commands-dataset/)
is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [audio credits](https://simone-ragusini.trail-seahorse.workers.dev/lab/speech/credits)
identify the recordings and how they were processed. See [CITATION.cff](CITATION.cff)
to cite the project and dataset.
