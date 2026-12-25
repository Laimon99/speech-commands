import io
import tarfile
from dataclasses import replace

import numpy as np
import pytest

from fdl_speech_commands import audit, verification
from fdl_speech_commands.constants import LABELS, PROJECT_ROOT, REFERENCE_MANIFEST
from fdl_speech_commands.data import build_manifest, verify_archive, verify_manifest_checksum
from fdl_speech_commands.datasets import read_manifest
from fdl_speech_commands.evaluation import prediction_frame
from fdl_speech_commands.inference import load_inference_artifacts
from fdl_speech_commands.utils import ProjectError, read_json


def test_rebuild_from_recorded_inventory_with_lf(tmp_path):
    path = tmp_path / "manifest.csv"
    manifest = build_manifest(
        raw_dir=None, inventory_path=REFERENCE_MANIFEST.parent / "raw_inventory.csv", output=path
    )
    assert manifest.groupby("split").size().to_dict() == {
        "testing": 3081,
        "training": 22246,
        "validation": 3093,
    }
    assert b"\r" not in path.read_bytes()
    assert path.read_bytes() == REFERENCE_MANIFEST.read_bytes()
    assert read_json(path.with_suffix(".metadata.json")) == read_json(
        REFERENCE_MANIFEST.with_suffix(".metadata.json")
    )
    verify_manifest_checksum(path)
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ProjectError, match="SHA-256"):
        verify_manifest_checksum(path)


def test_wrong_archive_and_model_are_rejected(tmp_path, monkeypatch):
    path = tmp_path / audit.DEFAULT_MODEL_PATH.name
    path.write_bytes(b"corrupt")
    with pytest.raises(ProjectError, match="SHA-256"):
        verify_archive(path)
    monkeypatch.setattr(audit, "DEFAULT_MODEL_PATH", path)
    with pytest.raises(ProjectError, match="SHA-256"):
        audit.verify_model_files()


def test_extracted_wav_must_match_archive(tmp_path):
    archive = tmp_path / "test.tar.gz"
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"abc")
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("./a.wav")
        member.size = 3
        tar.addfile(member, io.BytesIO(b"abc"))
    verification.check_audio(archive, tmp_path, {"a.wav"})
    wav.write_bytes(b"xyz")
    with pytest.raises(ProjectError, match="differs"):
        verification.check_audio(archive, tmp_path, {"a.wav"})


@pytest.mark.parametrize("ids", ["a,yes\na,no", "a,yes\n,no"])
def test_missing_or_duplicate_ids_fail(tmp_path, ids):
    path = tmp_path / "predictions.csv"
    path.write_text(f"example_id,predicted_label\n{ids}\n")
    with pytest.raises(ProjectError, match="prediction IDs"):
        audit.read_predictions(path)


def test_replay_matches_by_id_and_detects_drift():
    labels = np.arange(len(LABELS))
    saved = prediction_frame(list(LABELS), labels, np.eye(len(labels))).set_index("example_id")
    replay = saved.iloc[::-1].copy()
    replay.loc["yes", "probability_yes"] -= 1e-6
    assert all(c["passed"] for c in verification.compare_predictions(replay, saved))
    replay.loc["yes", "probability_yes"] -= 1e-3
    replay.loc["no", "predicted_label"] = "yes"
    failed = {c["name"] for c in verification.compare_predictions(replay, saved) if not c["passed"]}
    assert failed == {"mismatched_rows", "max_probability_delta"}
    with pytest.raises(ProjectError, match="IDs"):
        verification.compare_predictions(replay.iloc[:-1], saved)


def test_replay_pipeline_on_included_clip():
    model, config = load_inference_artifacts()
    manifest = read_manifest(REFERENCE_MANIFEST)
    sample = manifest.loc[manifest["example_id"] == "scv1-027920"].copy()
    sample["path"] = "stop_scv1-027920.wav"
    config = replace(config, raw_dir=PROJECT_ROOT / "artifacts/demo")
    replay = verification._predict(model, config, sample, None, 0)
    saved = audit.read_predictions(
        PROJECT_ROOT
        / "artifacts/runs"
        / config.experiment_id
        / "evaluation_testing/predictions.csv"
    )
    assert all(
        c["passed"] for c in verification.compare_predictions(replay, saved.loc[replay.index])
    )


def test_missing_manifest_stops_replay_before_inference(tmp_path, monkeypatch):
    monkeypatch.setattr(verification, "WORK_ROOT", tmp_path)
    monkeypatch.setattr(verification, "MANIFEST_PATH", tmp_path / "missing.csv")
    with pytest.raises(ProjectError, match="prepare"):
        verification.verify_model()
    assert read_json(tmp_path / "verification/clean/summary.json")["status"] == "incomplete"
