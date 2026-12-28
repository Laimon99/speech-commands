# Three voice commands in the browser and offline

To hear all three clips, open the [browser demo](https://simone-ragusini.trail-seahorse.workers.dev/en/projects/speech-commands),
select **Try the model**, then **Try examples** and press **Play recording**. For the original audio, keep **Clean** selected.

To run the same examples offline with the saved Keras model, open a terminal in the repository root.
For the local microphone and file upload interface, run `uv run --locked fdl-speech app`.

## Setup check

```powershell
uv sync --locked --extra dev
uv run --locked fdl-speech doctor
```

## Portfolio example — correct STOP prediction

```powershell
uv run --locked fdl-speech infer artifacts/demo/stop_scv1-027920.wav
```

True label and predicted label: `stop`; model confidence approximately
`0.995348` (99.5% in the interface). This is example `scv1-027920` from the
official test split, originally `stop/022cd682_nohash_0.wav`.

Saved output: [correct_stop_prediction.json](../artifacts/demo/correct_stop_prediction.json).
Screenshot: [STOP in the local interface](../artifacts/demo/speech_commands_interface_stop.png).
This successful example was selected for presentation. Its confidence is not
the model's overall test accuracy.

## Demo A - correct but uncertain

```powershell
uv run --locked fdl-speech infer artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_audio/uncertain_correct_scv1-026407.wav
```

Ground truth and expected top prediction: `up`, confidence approximately `0.344`. The competing `left` probability is approximately `0.162`. This spoken-command example illustrates that a correct decision can remain ambiguous.

[Saved Up prediction](../artifacts/demo/correct_up_prediction.json)

## Demo B - confident failure

```powershell
uv run --locked fdl-speech infer artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_audio/high_confidence_error_scv1-026775.wav
```

Ground truth: `down`. Expected prediction: `no`, confidence approximately `0.9988`. This qualitative example demonstrates why aggregate calibration is not sufficient.

[Saved Down prediction](../artifacts/demo/failure_down_as_no_prediction.json)

## Compare the examples

Listen before reading the predicted label. Compare the top three probabilities
with the true word, especially for the incorrect prediction. If you cannot run
the model locally, inspect the saved JSON outputs alongside the WAV files.

## Dataset audio attribution

The demo WAV and qualitative error-analysis clips are excerpts from **Google
Speech Commands v0.01**, created by Google and contributors, distributed under
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
Source: [official archive](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz);
dataset reference: Pete Warden,
[Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition](https://arxiv.org/abs/1804.03209).

The STOP demo is an unchanged copy of `stop/022cd682_nohash_0.wav`.
The qualitative clips' original paths and selection types are recorded in
[qualitative_samples.csv](../artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_samples.csv);
they are exported one-second excerpts, with padding where needed.
The project's MIT code license does not replace the audio's CC BY 4.0 license.
