"""Generate independent Keras fixtures. Nothing under fixtures is served."""

import argparse
import csv

import librosa
import numpy as np
import soundfile as sf

from fdl_speech_commands.audit import verify_model_files
from fdl_speech_commands.constants import (
    DATASET_ARCHIVE,
    LABELS,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REFERENCE_MANIFEST,
    WORK_ROOT,
)
from fdl_speech_commands.data import verify_archive, verify_manifest_checksum
from fdl_speech_commands.datasets import read_manifest
from fdl_speech_commands.inference import (
    load_audio,
    load_inference_artifacts,
    predict_probabilities,
)
from fdl_speech_commands.utils import write_json
from fdl_speech_commands.verification import check_audio

ROOT = WORK_ROOT / "browser"
FIXTURES = ROOT / "fixtures"
EVAL = PROJECT_ROOT / "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing"


def included():
    yield "stop", PROJECT_ROOT / "artifacts/demo/stop_scv1-027920.wav"
    with (EVAL / "qualitative_samples.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            yield record["example_id"], EVAL / record["audio_clip"]


def generate_cases():
    clips = dict(included())
    spoken, _ = sf.read(clips["stop"], dtype="float32")
    tests = {
        "silence": np.zeros(16000),
        "one-sample": np.array([0.75]),
        "short": spoken[:8100],
        "long": np.tile(spoken, 2),
        "stereo": np.column_stack([spoken, 0.4 * spoken]),
        "quiet": spoken * 1e-4,
        "noise": np.random.default_rng(42).normal(0, 0.02, 16000),
        "saturated": np.clip(30 * spoken, -1, 1),
    }
    for key, waveform in tests.items():
        path = FIXTURES / f"{key}.wav"
        sf.write(path, waveform, 16000, subtype="PCM_16")
        clips[key] = path
    for name, original in included():
        source, _ = sf.read(original, dtype="float32")
        for rate in (8000, 44100, 48000):
            key = f"{name}-rate-{rate}"
            path = FIXTURES / f"{key}.wav"
            sf.write(
                path,
                librosa.resample(source, orig_sr=16000, target_sr=rate),
                rate,
                subtype="PCM_16",
            )
            clips[key] = path
    return clips


def full_split():
    verify_manifest_checksum(REFERENCE_MANIFEST)
    verify_archive(DATASET_ARCHIVE)
    manifest = read_manifest(REFERENCE_MANIFEST)
    test = manifest.loc[manifest["split"] == "testing"]
    check_audio(DATASET_ARCHIVE, RAW_DATA_DIR, set(test["path"]))
    with (EVAL / "predictions.csv").open(newline="") as stream:
        reference = {row["example_id"]: row for row in csv.DictReader(stream)}
    if len(test) != len(reference) or len(test) != 3081:
        raise ValueError("Incomplete test split")
    cases = []
    with (FIXTURES / "testing.pcm").open("wb") as stream:
        for row in test.itertuples(index=False):
            samples, rate = sf.read(
                RAW_DATA_DIR / row.path,
                dtype="int16",
                start=int(row.offset_samples),
                frames=16000,
                fill_value=0,
            )
            ref = reference[row.example_id]
            if rate != 16000 or samples.shape != (16000,) or ref["true_label"] != row.label:
                raise ValueError(row.example_id)
            stream.write(samples.astype("<i2").tobytes())
            cases.append(
                {
                    "id": row.example_id,
                    "truth": row.label,
                    "probabilities": [float(ref[f"probability_{label}"]) for label in LABELS],
                }
            )
    write_json(FIXTURES / "testing.json", cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    FIXTURES.mkdir(parents=True, exist_ok=True)
    verify_model_files()
    model, config = load_inference_artifacts()
    records = []
    for index, (name, path) in enumerate(generate_cases().items()):
        samples, _ = load_audio(path, config.features)
        prediction = predict_probabilities(samples, model, config.features)
        category = (
            "included"
            if index < 13
            else "edge"
            if sf.info(path).samplerate == 16000
            else "resampled"
        )
        records.append(
            {
                "id": name,
                "group": category,
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "probabilities": prediction.tolist(),
            }
        )
    write_json(FIXTURES / "cases.json", {"labels": LABELS, "cases": records})
    print(f"Generated {len(records)} reference cases", flush=True)
    if args.full:
        full_split()
        print("Verified original audio and assembled 3,081 test inputs")


if __name__ == "__main__":
    main()
