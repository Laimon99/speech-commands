# LinkedIn publication notes

## Copy and main attachment

- Copy-ready Italian text: [linkedin-post.it.txt](linkedin-post.it.txt).
- Main image: [real STOP prediction](../../artifacts/demo/speech_commands_interface_stop.png).
- Alt text in Italian: “Interfaccia Speech Commands Lab: un audio di un secondo
  contenente la parola stop viene classificato come STOP con confidenza del
  99,5%. Il pannello mostra anche le altre ipotesi e le probabilità delle 12 classi.”

The main attachment is a real screenshot, captured after uploading the audio
and running the local model. Its scores were not edited. The successful example
was selected for presentation; it does not estimate overall performance.

## Evidence

- Dataset example: scv1-027920, official testing split, true label stop.
- Original source: stop/022cd682_nohash_0.wav in Google Speech Commands v0.01.
- Local copy: [stop_scv1-027920.wav](../../artifacts/demo/stop_scv1-027920.wav).
- Rerun output: [correct_stop_prediction.json](../../artifacts/demo/correct_stop_prediction.json).
- Measured confidence: 0.9953480362892151; displayed as 99.5%.
- Overall test accuracy: 0.9311911716975008 on 3,081 examples; see
  [test metrics](../../artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/metrics.json).
- Noise findings: [robustness table](../../artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/robustness.csv).
- Audio source and license: [demo attribution](../demo_guide.md#dataset-audio-attribution).

## Before posting

The repository was private when checked on 26 September 2026. The link in the
draft will not work for general LinkedIn readers until the owner makes the
repository public or replaces it with an accessible artifact. No visibility
change or LinkedIn publication was performed.

The README and demo enhancements are local. The pre-existing interface changes
must be included in a future project publication together with the new screenshot,
audio and prediction output for the quick start and image to work from GitHub.

The wording attributes the project to the group. No unverified individual role,
teammate name, examination result or deployment claim has been added.

## Optional illustration

An initial conceptual cover was generated with the built-in imagegen tool.
It is superseded by the real screenshot for this post. The retained generation
prompt is in [cover-prompt.txt](cover-prompt.txt); it is not measured evidence.

The initial cover had unintended transparency. A corrected, fully opaque
[cover](speech-commands-cover-opaque.png) is also available, edited with the
built-in imagegen tool using [this prompt](cover-opaque-prompt.txt). Its PNG has
no alpha channel. This remains an optional conceptual illustration; the main
post attachment above is the real application screenshot.
