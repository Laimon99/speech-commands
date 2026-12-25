"""Replay the frozen model independently of model selection and training."""

from __future__ import annotations

import tarfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from rich.console import Console
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .audit import read_predictions, verify_model_files
from .constants import (
    BACKGROUND_NOISE_DIR,
    DATASET_ARCHIVE,
    LABELS,
    MANIFEST_PATH,
    PROJECT_ROOT,
    REFERENCE_MANIFEST,
    WORK_ROOT,
)
from .data import validate_manifest, verify_archive, verify_manifest_checksum
from .datasets import build_dataset, read_manifest
from .evaluation import (
    ROBUSTNESS_CONDITIONS,
    expected_calibration_error,
    logits_to_probabilities,
    prediction_frame,
    stratified_bootstrap_intervals,
)
from .inference import load_inference_artifacts
from .utils import ProjectError, ensure_directory, read_json, runtime_metadata, write_json

console = Console()
SCORE_ATOL = 1e-10
PROBABILITY_ATOL = 1e-4
ECE_ATOL = 1e-5
ECE = "expected_calibration_error_15_bins"
COLUMNS = [f"probability_{label}" for label in LABELS]


def check_audio(archive: Path, raw_dir: Path, paths: set[str]) -> None:
    """Compare every WAV consumed by the replay with its verified archive member."""
    remaining = paths.copy()
    for path in (raw_dir / BACKGROUND_NOISE_DIR).glob("*.wav"):
        if path.relative_to(raw_dir).as_posix() not in paths:
            raise ProjectError(f"Unexpected noise source: {path.name}")
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            name = member.name.removeprefix("./")
            if name not in remaining:
                continue
            if not member.isfile() or not (raw_dir / name).is_file():
                raise ProjectError(f"Missing test recording: {name}")
            with source.extractfile(member) as stream:
                if stream.read() != (raw_dir / name).read_bytes():
                    raise ProjectError(f"Test audio differs from archive: {name}")
            remaining.remove(name)
    if remaining:
        raise ProjectError(f"Missing from archive: {sorted(remaining)[:3]}")


def _predict(model, config, manifest, snr, shift) -> pd.DataFrame:
    dataset = build_dataset(
        manifest,
        config.raw_dir,
        config.features,
        split="testing",
        batch_size=config.training.batch_size,
        include_metadata=True,
        corruption_snr_db=snr,
        time_shift_samples=shift,
    )
    frames = []
    for features, labels, metadata in dataset:
        ids = [value.decode("utf-8") for value in metadata["example_id"].numpy()]
        probabilities = logits_to_probabilities(model(features, training=False).numpy())
        if not np.isfinite(probabilities).all():
            raise ProjectError("Non-finite model probabilities")
        frames.append(prediction_frame(ids, labels.numpy(), probabilities))
    frame = pd.concat(frames, ignore_index=True).set_index("example_id")
    truth = manifest.loc[manifest["split"] == "testing"].set_index("example_id")["label"]
    if not frame["true_label"].sort_index().equals(truth.sort_index()):
        raise ProjectError("Inference IDs or labels differ from the prepared split")
    return frame.loc[truth.index]


def _check(name: str, actual: float, expected: float, tolerance: float = SCORE_ATOL) -> dict:
    if not np.isfinite([actual, expected]).all():
        raise ProjectError(f"Non-finite value for {name}")
    delta = abs(float(actual) - float(expected))
    return dict(
        name=name,
        observed=actual,
        expected=expected,
        absolute_error=delta,
        tolerance=tolerance,
        passed=delta <= tolerance,
    )


def compare_predictions(frame: pd.DataFrame, saved: pd.DataFrame) -> list[dict]:
    if (
        not saved.index.is_unique
        or not frame.index.is_unique
        or not frame.index.sort_values().equals(saved.index.sort_values())
    ):
        raise ProjectError("Test IDs differ from recorded predictions")
    saved = saved.loc[frame.index]
    fields = ["true_index", "true_label", "predicted_index", "predicted_label", "correct"]
    mismatches = (frame[fields] != saved[fields]).any(axis=1)
    delta = np.abs(frame[COLUMNS].to_numpy() - saved[COLUMNS].to_numpy())
    return [
        _check("mismatched_rows", int(mismatches.sum()), 0, 0),
        _check("max_probability_delta", float(delta.max()), 0, PROBABILITY_ATOL),
        _check(
            "max_confidence_delta",
            float(np.max(np.abs(frame["confidence"].to_numpy() - saved["confidence"].to_numpy()))),
            0,
            PROBABILITY_ATOL,
        ),
    ]


def _confusion(frame: pd.DataFrame) -> np.ndarray:
    return confusion_matrix(
        frame["true_index"], frame["predicted_index"], labels=np.arange(len(LABELS))
    )


def _clean_checks(frame: pd.DataFrame, evaluation: Path, output: Path) -> list[dict]:
    metrics = read_json(evaluation / "metrics.json")
    saved = read_predictions(evaluation / "predictions.csv")
    checks = compare_predictions(frame, saved)
    labels = frame["true_index"].to_numpy()
    predicted = frame["predicted_index"].to_numpy()
    matrix = _confusion(frame)
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
        output / "confusion.csv", lineterminator="\n"
    )
    checks.append(
        _check(
            "different_confusion_cells", int(np.count_nonzero(matrix != _confusion(saved))), 0, 0
        )
    )
    report = classification_report(
        labels,
        predicted,
        labels=np.arange(len(LABELS)),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    classes = pd.DataFrame(report).T.loc[list(LABELS)]
    classes.to_csv(output / "classes.csv", lineterminator="\n")
    reference = pd.read_csv(evaluation / "classification_report.csv", index_col=0).loc[
        list(LABELS), classes.columns
    ]
    for column in classes:
        delta = np.abs(classes[column].to_numpy() - reference[column].to_numpy())
        checks.append(_check(f"max_class_{column}_delta", float(delta.max()), 0))
    ece, calibration = expected_calibration_error(labels, frame[COLUMNS].to_numpy())
    calibration.to_csv(output / "calibration_bins.csv", index=False, lineterminator="\n")
    scores = {
        "examples": len(frame),
        "accuracy": accuracy_score(labels, predicted),
        "balanced_accuracy": balanced_accuracy_score(labels, predicted),
        "macro_f1": report["macro avg"]["f1-score"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }
    checks.extend(_check(name, value, metrics[name]) for name, value in scores.items())
    checks.append(_check(ECE, ece, metrics[ECE], ECE_ATOL))
    intervals = stratified_bootstrap_intervals(labels, predicted)
    expected = metrics["bootstrap_confidence_intervals"]
    for key in ("seed", "resamples"):
        checks.append(_check(key, intervals[key], expected[key], 0))
    for metric in ("accuracy", "macro_f1"):
        for key in ("lower_95", "upper_95"):
            checks.append(_check(f"{metric}_{key}", intervals[metric][key], expected[metric][key]))
    return checks


def verify_model(*, robustness: bool = False) -> Path:
    started = perf_counter()
    output = ensure_directory(
        WORK_ROOT / "verification" / ("robustness" if robustness else "clean")
    )
    summary = output / "summary.json"
    runtime = runtime_metadata()
    write_json(summary, {"status": "incomplete", "runtime": runtime})
    verify_model_files()
    verify_manifest_checksum(REFERENCE_MANIFEST)
    verify_manifest_checksum(MANIFEST_PATH)
    source = verify_archive(DATASET_ARCHIVE)
    manifest = read_manifest(MANIFEST_PATH)
    model, config = load_inference_artifacts()
    validate_manifest(manifest, config.raw_dir)
    paths = set(manifest.loc[manifest["split"] == "testing", "path"])
    console.print(f"Checking {len(paths):,} source WAVs against the verified archive...")
    check_audio(DATASET_ARCHIVE, config.raw_dir, paths)
    evaluation = PROJECT_ROOT / "artifacts" / "runs" / config.experiment_id / "evaluation_testing"
    reference = pd.read_csv(evaluation / "robustness.csv", index_col="condition")
    conditions = ROBUSTNESS_CONDITIONS if robustness else ROBUSTNESS_CONDITIONS[:1]
    checks = []
    for name, snr, shift in conditions:
        frame = _predict(model, config, manifest, snr, shift)
        accuracy = accuracy_score(frame["true_index"], frame["predicted_index"])
        f1 = f1_score(
            frame["true_index"], frame["predicted_index"], average="macro", zero_division=0
        )
        console.print(
            f"{name}: {frame['correct'].sum()}/{len(frame)} correct, accuracy {accuracy:.4%}, macro-F1 {f1:.6f}"
        )
        if name == "clean":
            frame.to_csv(output / "predictions.csv", lineterminator="\n")
            checks.extend(_clean_checks(frame, evaluation, output))
        checks.append(_check(f"{name}.accuracy", accuracy, reference.at[name, "accuracy"]))
        checks.append(_check(f"{name}.macro_f1", f1, reference.at[name, "macro_f1"]))
    failed = [check["name"] for check in checks if not check["passed"]]
    write_json(
        summary,
        {
            "status": "failed" if failed else "passed",
            "runtime": runtime,
            "elapsed_seconds": perf_counter() - started,
            "experiment": config.experiment_id,
            "archive_sha256": source["archive_sha256"],
            "manifest_sha256": read_json(REFERENCE_MANIFEST.with_suffix(".metadata.json"))[
                "manifest_sha256"
            ],
            "model_files": read_json(PROJECT_ROOT / "configs/reference_checksums.json"),
            "source_wavs": len(paths),
            "checks": checks,
        },
    )
    pd.DataFrame(checks).to_csv(output / "checks.csv", index=False, lineterminator="\n")
    if failed:
        raise ProjectError(f"Verification failed for {', '.join(failed)}. See {summary}")
    return summary
