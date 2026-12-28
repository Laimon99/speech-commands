# Speech Commands Lab

[Try the public demo](https://simone-ragusini.trail-seahorse.workers.dev/en/projects/speech-commands)

The browser matched all 3,081 saved Keras decisions. Of these, 2,869 were
correct (93.12%). No training or model selection was repeated.

Try **Down** first. With clean audio the model predicts *No* (99.88%).
With the strongest noise it predicts *Down* (99.29%). This one clip improves
while accuracy across the [test set](../docs/verification.md) falls to 82.02%.
Compare the two recordings and expand **Explore model details** to inspect
the log-mel spectrogram, all 12 scores and local inference time. The JSON
export contains settings and results, with no audio or filename.

## Run locally

Use PowerShell on Windows from the repository root with uv, Python 3.13,
Node.js 24, npm and Microsoft Edge. The first build needs internet access to
install dependencies and [prepare Speech Commands v0.01](../docs/reproducibility.md#2-replay-all-test-audio-with-the-saved-model).
The noise builder uses original files from that dataset, even in quick mode.

```powershell
uv sync --locked --extra dev
uv run --locked fdl-speech download
uv run --locked fdl-speech prepare
pwsh -File browser/run.ps1 -Full
node browser/serve.mjs 4174
```

Open [the local preview](http://127.0.0.1:4174/). Stop it with Ctrl+C.
Only `work/browser/site/` is served. Keep the fixtures, raw sources, test
outputs and environments outside it. Run the build again after changing the
sources. Omit `-Full` to skip the full test split. See `work/browser/` for
`quick.json` or `full.json`, `preview.json` and screenshots.
[Streamlit](../docs/interface_guide.md) remains available independently.

For an additional WebKit test in an emulated iPhone 13 viewport, run the
following after the build in another PowerShell window at the repository root.

```powershell
$env:PLAYWRIGHT_BROWSERS_PATH="$PWD/work/browsers"
node work/browser-tools/node_modules/playwright-core/cli.js install webkit
node browser/mobile.mjs
```

## Audio and inference

- Try Stop, Up and Down without granting permissions. Recording only starts
  on request and lasts up to three seconds. Alternatively, open a mono or
  stereo 16-bit PCM WAV up to 20 MiB at 8, 16, 44.1 or 48 kHz. A slider
  lets you change the selected one-second window on longer recordings.
  Short clips are padded with silence. Very quiet audio can still elicit
  a prediction. No recording is sent to a server.
- WAV decoding reads PCM directly, averages channels and converts to 16 kHz.
  Native resampling initially changed one 8 kHz probability by 0.01235,
  above the 0.01 limit. The current phase filters use the locked soxr HQ response.
- The demo uses the evaluation split's noise excerpts and RMS scaling at
  20, 10 and 0 dB. The [credits](static/credits.html) identify the original
  audio and offsets. Personal clips use the Stop noise excerpt. The fallback
  WAV files are for example playback only. Inference uses the live mix.
- The exporter checks the Keras and YAML digests. It maps the saved e05
  architecture to ONNX opset 17, including the learned normalizer, convolution
  blocks, both reset-after GRU directions and 12-class output.
  A real FFT uses 98 periodic Hann windows of 480 samples, a 160-sample hop and
  512 FFT points. The graph takes a 98 × 257 power spectrum, applies the
  TensorFlow mel matrix and returns 98 × 40 log-mel features and class scores.
- ONNX 1.24.0 is installed separately under `work/browser-deps/`. The npm
  lockfile pins ONNX Runtime Web 1.31.1 and Playwright Core 1.66.1 under
  `work/browser-tools/`. Inference runs on CPU with single-threaded WebAssembly.

## Observed comparisons on 25 December 2026

Windows 11, Edge 159.0.4402.78 headless, Python 3.13, TensorFlow 2.22.1.
The predicted class must match exactly. The absolute limit applies to every
one of the 12 probabilities. The limits were set before testing.

| Inputs | Matching decisions | Largest absolute difference (rounded up) | Limit |
| --- | ---: | ---: | ---: |
| Included WAV clips vs fresh Keras | 13/13 | 0.00000087 | 0.0001 |
| Native edge cases vs fresh Keras | 8/8 | 0.00000026 | 0.0001 |
| 13 clips × 3 other rates vs fresh Keras | 39/39 | 0.00000652 | 0.01 |
| Example mixes vs fresh TensorFlow pipeline | 9/9 | 0.00000471 | 0.0001 |
| Test PCM vs recorded Keras evaluation | 3,081/3,081 | 0.00003810 | 0.0001 |

The eight edge cases cover silence, one sample, short and long audio, stereo,
quiet speech, noise and clipping. Four invalid inputs were rejected. The full
run checks the archive, test WAV sources, manifest and IDs before sending PCM
through the local test driver. It bypasses WAV decoding for the full split.
The examples overlap with the test set. Only the full split measures accuracy.

Local initialization took 346 ms, first inference 28.8 ms, subsequent median
4.4 ms and p95 7.4 ms. Times include feature extraction and classification,
excluding decoding and harness transfers. The desktop preview displayed its
first result in 400 ms over loopback. A fresh Edge test over HTTPS took 5.34 seconds
to show its first result on this connection, including downloading the runtime.

The Edge tests exercised keyboard controls, drag and drop, JSON export,
playback, simulated microphone input, denied and unavailable permissions,
load failures and recovery, and eight widths from 320 to 1,366 CSS pixels.
Nine axe-core scans found no violations. These checks do not certify accessibility.
The harness observed no external requests or network writes during interaction.
External credit links open only on demand.

WebKit 27.2 on Windows passed five mobile test cases, including a 44.1 kHz
upload and playback of both versions of Down using the static fallback.
This port lacked Web Audio and microphone access. Playback of personal clips
depends on browser audio support. Physical phones, microphone hardware and
acoustic quality remain unverified.

## Link previews

The canonical URL, Open Graph tags and large-image card are in
[`static/index.html`](static/index.html). The [1200 × 630 PNG](static/social-preview.png)
is served with the demo, independently of the repository's GitHub preview.
The interface test opens the page with JavaScript disabled, compares the
metadata and checks that the image decodes at the declared size. Local runs
resolve the image path against the local server. After deploying, run the
live checks below before refreshing any cached social preview.

## Static hosting decision

Checked on 25 December 2026 against Cloudflare's
[billing rules](https://developers.cloudflare.com/workers/static-assets/billing-and-limitations/)
and [Workers Free limits](https://developers.cloudflare.com/workers/platform/limits/).
A static-only upload built locally fits the documented free tier.

| Resource | Static build | Workers Free |
| --- | ---: | ---: |
| Public assets | 37 | 20,000 |
| Largest single file (WASM) | 14.16 MiB | 25 MiB |
| ONNX model | 1.16 MiB | 25 MiB per file |
| Total uncompressed files | 17.41 MiB | Per-file limit applies |

Use static assets alone with no custom Worker script, external runtime CDN,
paid API, storage binding or hosted build. Static asset requests are free and
unlimited. Worker invocations have separate quotas and may return HTTP 429 on
Free. The local size check fails if a file or count limit is exceeded. In that
case keep the local preview and reduce assets before deployment. Avoid bundling
unused WASM variants. See [ONNX Runtime Web deployment](https://onnxruntime.ai/docs/tutorials/web/deploy.html).

## Distribution and verification

[Public credits](https://simone-ragusini.trail-seahorse.workers.dev/lab/speech/credits)
identify Pete Warden, Speech Commands v0.01, the source files, modifications,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the license texts.
The original archive and background noise documentation specify the same terms.
The three unmodified example waveforms match the training dataset's held-out WAVs
sample for sample. The demo mixes attributed excerpts of synthetic white noise.

Simone Ragusini trained E05 in this project. The training code builds the network
from its own layers and uses no third-party pretrained checkpoint. The author
approved serving the converted parameters for inference. Anyone with the demo
URL can download them. The project's MIT license covers the code. No separate
reuse license is specified for the weights. The original Keras artifact, training
files and test harness stay outside the public directory.

The build copies the project license and Inter OFL 1.1 notice. The runtime
[MIT license](https://github.com/microsoft/onnxruntime/blob/v1.31.1/LICENSE)
and [third-party notices](https://github.com/microsoft/onnxruntime/blob/v1.31.1/ThirdPartyNotices.txt)
are from ONNX Runtime tag v1.31.1, commit
`6af1a932e2286d5c58166085d24c68783033edee`. Refresh both if upgrading.

The first public release on 25 December 2026 used Wrangler 4.177.0, version ID
`137e487f-af5a-4f43-b14a-5676bef3b0d4`. Its ONNX SHA-256 is
`4802e179bf6930aa45684dd67679724b2dd87de8812572b3a00d59f25760c931`.
The static project has no application script, external inference service or
storage binding. The cost assessment uses the static asset rules.

After the local build, stage only the allowlisted files and validate locally.

```powershell
node browser/pack.mjs
wrangler deploy --config browser/wrangler.toml --dry-run
```

The [portfolio project page](https://simone-ragusini.trail-seahorse.workers.dev/en/projects/speech-commands)
opens the integrated demo. The standalone host redirects its root to that page
and keeps the original build at `/original` for regression checks. The live
verification below checks both the redirect and the standalone build.

For an approved release, refresh the portfolio assets separately. Preserve the
redirect and the `original.html` copy of the entry point when publishing to the
standalone host. Keep the manifest outside the served directory.

```powershell
node browser/verify-live.mjs
node browser/interface.mjs --live
$env:PLAYWRIGHT_BROWSERS_PATH="$PWD/work/browsers"
node browser/mobile.mjs --live
```

In the first release, all 36 public assets matched their local SHA-256 digests. The test page,
noise metadata, publication manifest and headers file returned 404. The Edge
suite passed over HTTPS, including uploads, simulated microphone, persistent
voice prompts, nine noise comparisons and nine accessibility scans. A separate
320 px touch test confirmed that all ten words fit during recording. All five
WebKit checks passed. These tests use no personal recordings.

For a [rollback](https://developers.cloudflare.com/workers/versions-and-deployments/rollbacks/)
after a later release, select the last verified version of `speech-commands`
and check the live files again. This first release has no earlier public
version. To take it offline, disable its workers.dev route. The local demo
and Streamlit remain independent.
