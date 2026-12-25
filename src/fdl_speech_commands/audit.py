from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from math import isclose
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from tensorflow import keras

from .constants import LABELS, PROJECT_ROOT, REFERENCE_MANIFEST
from .data import validate_manifest, verify_manifest_checksum
from .datasets import read_manifest
from .inference import DEFAULT_CONFIG_PATH, DEFAULT_MODEL_PATH
from .utils import ProjectError, read_json, sha256_file

console = Console()


@dataclass(frozen=True)
class AuditCheck:
    name: str
    passed: bool
    evidence: str


FINAL_REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "pyproject.toml",
    "uv.lock",
    "configs/reference_checksums.json",
    "docs/verification.md",
    "docs/verification_checks.csv",
    "configs/e01_mfcc_mlp.yaml",
    "configs/e02_logmel_cnn.yaml",
    "configs/e03_logmel_dscnn.yaml",
    "configs/e04_logmel_dscnn_aug.yaml",
    "configs/e05_logmel_crnn_aug.yaml",
    "data/processed/dataset_source.json",
    "data/processed/raw_inventory.csv",
    "data/processed/manifest.csv",
    "data/processed/manifest.metadata.json",
    "artifacts/tables/eda_summary.json",
    "artifacts/tables/experiment_leaderboard.csv",
    "artifacts/tables/robustness_ablation_validation.csv",
    "artifacts/tables/seed_stability_validation.summary.json",
    "artifacts/figures/eda/class_spectrogram_examples.png",
    "artifacts/figures/eda/duration_and_energy.png",
    "artifacts/figures/experiment_leaderboard.png",
    "artifacts/figures/robustness_ablation_validation.png",
    "artifacts/models/speech_commands_best.keras",
    "artifacts/models/speech_commands_best.yaml",
    "artifacts/models/selection.json",
    "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/metrics.json",
    "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/predictions.csv",
    "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/classification_report.csv",
    "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/confusion_matrices.png",
    "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/reliability_diagram.png",
    "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/robustness.csv",
    "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_samples.csv",
    "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_gallery.png",
    "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_audio/high_confidence_error_scv1-026775.wav",
    "artifacts/runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_audio/uncertain_correct_scv1-026407.wav",
    "docs/data_card.md",
    "docs/experiment_protocol.md",
    "docs/final_report.md",
    "docs/model_card.md",
    "docs/reproducibility.md",
    "docs/demo_guide.md",
    "docs/references.bib",
    "docs/interface_guide.md",
    "artifacts/demo/stop_scv1-027920.wav",
    "artifacts/demo/correct_stop_prediction.json",
    "artifacts/demo/speech_commands_interface_stop.png",
    "scripts/reproduce.ps1",
    "scripts/reproduce.sh",
)


def _contains_placeholder(text: str) -> bool:
    return bool(re.search(r"\b(TBD|TODO|PLACEHOLDER|INSERT FULL NAME)\b", text, re.I))


def _check_required_files() -> AuditCheck:
    missing = [path for path in FINAL_REQUIRED_FILES if not (PROJECT_ROOT / path).is_file()]
    return AuditCheck(
        "reference files",
        not missing,
        "all present" if not missing else "missing: " + ", ".join(missing),
    )


def _check_placeholders() -> AuditCheck:
    offenders: list[str] = []
    paths = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "CITATION.cff",
        PROJECT_ROOT / "pyproject.toml",
    ]
    paths.extend((PROJECT_ROOT / "docs").glob("*.md"))
    for path in paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if _contains_placeholder(text):
            offenders.append(path.relative_to(PROJECT_ROOT).as_posix())

    return AuditCheck(
        "no unresolved placeholders",
        not offenders,
        "none found" if not offenders else ", ".join(offenders),
    )


def _check_git_clean() -> AuditCheck:
    if not (PROJECT_ROOT / ".git").exists():
        return AuditCheck("Git worktree", True, "source archive, Git check skipped")
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()
    return AuditCheck("clean Git worktree", not status, "clean" if not status else status[:500])


def _check_manifest() -> AuditCheck:
    if not REFERENCE_MANIFEST.exists():
        return AuditCheck("recorded split integrity", False, "manifest missing")
    try:
        verify_manifest_checksum(REFERENCE_MANIFEST)
        manifest = read_manifest(REFERENCE_MANIFEST)
        validate_manifest(manifest, raw_dir=None)
    except Exception as error:
        return AuditCheck("recorded split integrity", False, str(error))
    return AuditCheck(
        "recorded split integrity",
        True,
        f"{len(manifest):,} examples; speakers and silence regions disjoint",
    )


def verify_model_files() -> None:
    checksums = read_json(PROJECT_ROOT / "configs" / "reference_checksums.json")
    for path in (DEFAULT_MODEL_PATH, DEFAULT_CONFIG_PATH):
        if not path.is_file() or sha256_file(path) != checksums[path.name]:
            raise ProjectError(f"Missing reference file or SHA-256 mismatch: {path.name}")


def read_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame["example_id"].isna().any() or not frame["example_id"].is_unique:
        raise ProjectError("Missing or duplicate prediction IDs")
    return frame.set_index("example_id")


def _verify_predictions(evaluation: Path, metrics: dict) -> int:
    manifest = read_manifest(REFERENCE_MANIFEST)
    expected = manifest.loc[manifest["split"] == "testing"].set_index("example_id")["label"]
    predictions = read_predictions(evaluation / "predictions.csv")
    truth = predictions["true_label"]
    predicted = predictions["predicted_label"]
    if not truth.sort_index().equals(expected.sort_index()) or len(truth) != metrics["examples"]:
        raise ProjectError("Prediction IDs or labels differ from the recorded test split")
    if not predicted.isin(LABELS).all():
        raise ProjectError("Unexpected predicted label")
    scores = {
        "accuracy": accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(truth, predicted),
    }
    for key, actual in scores.items():
        if not isclose(actual, metrics[key], abs_tol=1e-10):
            raise ProjectError(f"Recorded {key} differs from the saved predictions")
    return len(truth)


def _check_model_and_metrics() -> AuditCheck:
    model_path = DEFAULT_MODEL_PATH
    selection_path = PROJECT_ROOT / "artifacts" / "models" / "selection.json"
    if not model_path.exists() or not selection_path.exists():
        return AuditCheck("loadable final model and metrics", False, "model or selection missing")
    try:
        verify_model_files()
        selection = read_json(selection_path)
        evaluation = (
            PROJECT_ROOT
            / "artifacts"
            / "runs"
            / selection["selected_experiment"]
            / "evaluation_testing"
        )
        metrics = read_json(evaluation / "metrics.json")
        n = _verify_predictions(evaluation, metrics)
        model = keras.models.load_model(model_path)
        output_classes = int(model.output_shape[-1])
        bootstrap_count = metrics["bootstrap_confidence_intervals"]["resamples"]
        passed = (
            output_classes == len(LABELS)
            and model.count_params() == metrics["parameters"]
            and bootstrap_count == 10_000
        )
        evidence = (
            f"{n} predictions, {output_classes} outputs; accuracy={metrics['accuracy']:.4f}; "
            f"macro-F1={metrics['macro_f1']:.4f}; bootstrap={bootstrap_count:,}"
        )
        return AuditCheck("loadable final model and metrics", passed, evidence)
    except Exception as error:
        return AuditCheck("loadable final model and metrics", False, str(error))


def audit_project() -> list[AuditCheck]:
    return [
        _check_required_files(),
        _check_placeholders(),
        _check_git_clean(),
        _check_manifest(),
        _check_model_and_metrics(),
    ]


def print_audit(checks: list[AuditCheck]) -> None:
    table = Table(title="Reference artifact audit")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Evidence")
    for check in checks:
        table.add_row(
            check.name,
            "[green]PASS[/]" if check.passed else "[red]FAIL[/]",
            check.evidence,
        )
    console.print(table)
