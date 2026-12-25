# Local model-testing interface

The Streamlit interface runs entirely on the local computer and uses the committed promoted
model. It does not upload recordings or predictions to an external service.

## Start the interface

Open PowerShell in the repository root and run:

```powershell
uv sync --locked --extra dev
uv run --locked fdl-speech app
```

The default browser opens `http://localhost:8501`. If it does not open automatically, visit
that address manually. Stop the server with `Ctrl+C` in PowerShell.

![Speech Commands Lab correctly predicts STOP with 99.5% confidence for the selected demo WAV](../artifacts/demo/speech_commands_interface_stop.png)

To use another port or avoid opening a browser automatically:

```powershell
uv run --locked fdl-speech app --port 8502 --no-open-browser
```

## Record from the microphone

1. Select **Registra dal microfono**.
2. Give the browser microphone permission when requested.
3. Record one English command, ideally with little leading silence.
4. Play back the recording and select **Analizza audio**.

The target commands are `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, and
`go`. Other words should map to `unknown`; a silent clip should map to `silence`.

## Upload an audio file

Select **Carica un file** and choose a WAV, FLAC, OGG, or MP3 file up to 20 MB. The application
decodes the audio as mono, resamples it to 16 kHz, and analyzes the first second. Shorter audio
is zero-padded, exactly like the command-line inference path.

## Interpret the result

- **Predizione** is the class with the highest probability.
- **Confidenza** is that class probability, not a guarantee that the answer is correct.
- **Prime tre ipotesi** exposes close alternatives.
- **Distribuzione sulle 12 classi** shows target commands plus `unknown` and `silence`.
- The expandable diagnostics contain the processed waveform and exact probabilities.

Use **Scarica risultato JSON** to save a traceable prediction. For meaningful real-world tests,
try several speakers, microphones, distances, background-noise levels, and repeated recordings.

## Troubleshooting

- On the first analysis, TensorFlow can take tens of seconds to load on CPU. Later predictions
  reuse the in-memory model and are faster.
- If microphone recording is unavailable, check the browser and Windows microphone permissions,
  or use file upload.
- If a long recording gives a surprising prediction, remember that only its first second is
  analyzed.
