import csv
import json
from dataclasses import replace

import pytest

from fdl_speech_commands.audit import (
    _check_manifest,
    _check_model_and_metrics,
    _contains_placeholder,
    _verify_predictions,
)
from fdl_speech_commands.config import load_config
from fdl_speech_commands.constants import PROJECT_ROOT, WORK_ROOT
from fdl_speech_commands.evaluation import evaluate_run
from fdl_speech_commands.inference import (
    load_audio,
    load_inference_artifacts,
    predict_probabilities,
    summarize_probabilities,
)
from fdl_speech_commands.utils import ProjectError

ARTIFACTS = PROJECT_ROOT / "artifacts"
EVALUATION = ARTIFACTS / "runs/e05_logmel_crnn_aug/evaluation_testing"


def test_placeholder_detection_is_case_insensitive() -> None:
    assert _contains_placeholder("insert full name")
    assert _contains_placeholder("TODO: final review")
    assert not _contains_placeholder("All authors are named")


def test_reference_model_predictions_and_splits() -> None:
    for check in (_check_manifest(), _check_model_and_metrics()):
        assert check.passed, check.evidence


def test_inconsistent_metrics_fail_the_audit() -> None:
    metrics = json.loads((EVALUATION / "metrics.json").read_text())
    metrics["macro_f1"] = 0.0
    with pytest.raises(ProjectError, match="macro_f1"):
        _verify_predictions(EVALUATION, metrics)


def test_all_reference_clips_match_saved_predictions() -> None:
    model, config = load_inference_artifacts()
    with (EVALUATION / "qualitative_samples.csv").open(newline="") as stream:
        samples = [(EVALUATION / row["audio_clip"], row) for row in csv.DictReader(stream)]
    demo = json.loads((ARTIFACTS / "demo/correct_stop_prediction.json").read_text())
    samples.append((PROJECT_ROOT / demo["audio_path"], demo))
    assert len({path for path, _ in samples}) == 13
    for path, expected in samples:
        audio, _ = load_audio(path, config.features)
        output = summarize_probabilities(predict_probabilities(audio, model, config.features))
        assert output["predicted_label"] == expected["predicted_label"], path.name
        assert output["confidence"] == pytest.approx(float(expected["confidence"]), abs=1e-4)


def test_recorded_evaluation_cannot_be_overwritten() -> None:
    with pytest.raises(ProjectError, match="read-only"):
        evaluate_run(EVALUATION.parent)


@pytest.mark.parametrize("run_id", [".", "..", "a/b", r"a\b", "C:/runs"])
def test_run_ids_are_single_directory_names(run_id: str) -> None:
    config = load_config(PROJECT_ROOT / "configs/e01_mfcc_mlp.yaml")
    assert config.manifest.is_relative_to(WORK_ROOT)
    with pytest.raises(ValueError, match="directory name"):
        replace(config, experiment_id=run_id).validate()


def test_new_report_is_isolated_from_reference(tmp_path, monkeypatch) -> None:
    from shutil import copytree

    from fdl_speech_commands import reporting

    monkeypatch.setattr(reporting, "WORK_ROOT", tmp_path)
    copytree(ARTIFACTS, tmp_path / "artifacts")
    output = reporting.generate_final_report(tmp_path / "docs/final_report.md")
    assert output.read_text(encoding="utf-8") == (PROJECT_ROOT / "docs/final_report.md").read_text(
        encoding="utf-8"
    )
    card = output.with_name("model_card.md").read_text(encoding="utf-8")
    environment = json.loads((EVALUATION.parent / "environment.json").read_text())
    assert f"TensorFlow {environment['tensorflow']} with Keras {environment['keras']}" in card
    assert "verification.md" not in card


def test_finalize_refuses_to_repeat_a_test(tmp_path, monkeypatch) -> None:
    from fdl_speech_commands import cli

    monkeypatch.setattr(cli, "WORK_ROOT", tmp_path)
    saved = tmp_path / "artifacts/runs/experiment/evaluation_testing/metrics.json"
    saved.parent.mkdir(parents=True)
    saved.write_text("{}")
    with pytest.raises(ProjectError, match="already exists"):
        cli.finalize_command()
    assert saved.read_text() == "{}"
