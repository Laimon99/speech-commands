"""Build three attributed test-region noise samples and independent TF references."""

import math

import soundfile as sf
import tensorflow as tf

from fdl_speech_commands.audit import verify_model_files
from fdl_speech_commands.constants import (
    BACKGROUND_NOISE_DIR,
    BACKGROUND_SPLIT_FRACTIONS,
    RAW_DATA_DIR,
    REFERENCE_MANIFEST,
    WORK_ROOT,
)
from fdl_speech_commands.datasets import build_dataset, load_noise_bank, read_manifest
from fdl_speech_commands.inference import load_inference_artifacts
from fdl_speech_commands.utils import write_json

KEYS = {"stop": "scv1-027920", "up": "scv1-026407", "down": "scv1-026775"}


def main():
    verify_model_files()
    model, config = load_inference_artifacts()
    site = WORK_ROOT / "browser/site"
    fixtures = WORK_ROOT / "browser/fixtures"
    fixtures.mkdir(exist_ok=True, parents=True)
    if not (RAW_DATA_DIR / BACKGROUND_NOISE_DIR).is_dir():
        raise FileNotFoundError(
            "Run uv run --locked fdl-speech download for the original noise files."
        )
    bank = load_noise_bank(RAW_DATA_DIR, "testing").numpy()
    origins = []
    start, end = BACKGROUND_SPLIT_FRACTIONS["testing"]
    for path in sorted((RAW_DATA_DIR / BACKGROUND_NOISE_DIR).glob("*.wav")):
        n = sf.info(path).frames
        for offset in range(math.ceil(n * start), math.floor(n * end) - 15999, 16000):
            origins.append({"file": path.name, "startSample": offset})
    if len(origins) != len(bank):
        raise ValueError("Unexpected noise bank")
    credits = {}
    manifest = (
        read_manifest(REFERENCE_MANIFEST)
        .set_index("example_id")
        .loc[list(KEYS.values())]
        .reset_index()
    )
    for key, example_id in KEYS.items():
        i = int(tf.strings.to_hash_bucket_fast(example_id, len(bank)))
        credits[key] = origins[i]
        bank[i].astype("<f4").tofile(site / f"{key}-noise.bin")
        print(key, origins[i])
    write_json(site / "noise-sources.json", credits)
    expected = []
    for snr in (20, 10, 0):
        dataset = build_dataset(
            manifest,
            RAW_DATA_DIR,
            config.features,
            split="testing",
            batch_size=3,
            corruption_snr_db=float(snr),
            include_metadata=True,
        )
        for features, _, metadata in dataset:
            output = tf.nn.softmax(model(features, training=False)).numpy()
            for index, key in enumerate(KEYS):
                if metadata["example_id"][index].numpy().decode() != KEYS[key]:
                    raise ValueError(key)
                expected.append({"key": key, "snr": snr, "p": output[index].tolist()})
                # Native playback fallback for ports without Web Audio or Blob support.
                sf.write(
                    site / f"{key}-{snr}.wav",
                    metadata["waveform"][index].numpy(),
                    16000,
                    subtype="PCM_16",
                )
                metadata["waveform"][index].numpy().astype("<f4").tofile(
                    fixtures / f"{key}-{snr}.pcm"
                )
    write_json(fixtures / "noise.json", expected)


if __name__ == "__main__":
    main()
