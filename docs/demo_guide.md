# Offline inference demo

The demo is fully offline and uses the committed final model. Open the terminal in the repository root before the presentation.

For an audience-driven demo with live microphone recording or file upload, launch the local
interface with `uv run fdl-speech app`. See `docs/interface_guide.md` for the complete procedure.

## Setup check

```powershell
uv sync --extra dev
uv run fdl-speech doctor
```

## Portfolio example — correct STOP prediction

```powershell
uv run fdl-speech infer artifacts/demo/stop_scv1-027920.wav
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
uv run fdl-speech infer artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_audio/uncertain_correct_scv1-026407.wav
```

Ground truth and expected top prediction: `up`, confidence approximately `0.344`. The competing `left` probability is approximately `0.162`. This spoken-command example illustrates that a correct decision can remain ambiguous.

Saved output: `artifacts/demo/correct_up_prediction.json`.

## Demo B - confident failure

```powershell
uv run fdl-speech infer artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_audio/high_confidence_error_scv1-026775.wav
```

Ground truth: `down`. Expected prediction: `no`, confidence approximately `0.9988`. This qualitative example demonstrates why aggregate calibration is not sufficient.

Saved output: `artifacts/demo/failure_down_as_no_prediction.json`.

## Presentation procedure

1. Play the WAV once.
2. Ask the audience which word they hear.
3. Run the command and show the top-three probabilities.
4. Connect the result to slide 14: ambiguous acoustics can produce both low-confidence successes and rare overconfident failures.

If terminal time is limited, skip the live command and play the WAVs while showing the committed JSON outputs. No network access is required.

## Dataset audio attribution

The demo WAV and qualitative error-analysis clips are excerpts from **Google
Speech Commands v0.01**, created by Google and contributors, distributed under
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
Source: [official archive](https://download.tensorflow.org/data/speech_commands_v0.01.tar.gz);
dataset reference: Pete Warden,
[Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition](https://arxiv.org/abs/1804.03209).

The STOP demo is an unchanged copy of `stop/022cd682_nohash_0.wav`.
The qualitative clips' original paths and selection types are recorded in
[qualitative_samples.csv](../artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_samples.csv);
they are exported one-second excerpts, with padding where needed.
The project's MIT code license does not replace the audio's CC BY 4.0 license.
