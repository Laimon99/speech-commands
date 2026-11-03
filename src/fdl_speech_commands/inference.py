from __future__ import annotations

from pathlib import Path
from typing import Any, BinaryIO

import librosa
import numpy as np
import tensorflow as tf
from tensorflow import keras

from .config import ExperimentConfig, FeatureConfig, load_config
from .constants import LABELS, PROJECT_ROOT
from .features import extract_features
from .utils import ProjectError, write_json

DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "speech_commands_best.keras"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "artifacts" / "models" / "speech_commands_best.yaml"


def load_inference_artifacts(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> tuple[keras.Model, ExperimentConfig]:
    """Load the promoted model and the feature configuration used to train it."""
    model_path, config_path = map(Path, (model_path, config_path))
    if not model_path.exists() or not config_path.exists():
        raise ProjectError("Final model/config not found. Run model promotion after training.")
    return keras.models.load_model(model_path), load_config(config_path)


def prepare_waveform(waveform: np.ndarray, feature_config: FeatureConfig) -> np.ndarray:
    """Convert arbitrary mono samples to the exact one-clip model input."""
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    waveform = waveform[: feature_config.clip_samples]
    return np.pad(
        waveform,
        (0, max(0, feature_config.clip_samples - len(waveform))),
    ).astype(np.float32)


def load_audio(
    source: str | Path | BinaryIO,
    feature_config: FeatureConfig,
) -> tuple[np.ndarray, float]:
    """Decode, resample and pad/truncate an audio source for inference."""
    waveform, _ = librosa.load(source, sr=feature_config.sample_rate, mono=True)
    duration_seconds = len(waveform) / feature_config.sample_rate
    return prepare_waveform(waveform, feature_config), duration_seconds


def predict_probabilities(
    waveform: np.ndarray,
    model: keras.Model,
    feature_config: FeatureConfig,
) -> np.ndarray:
    """Run the model on one waveform and return class probabilities."""
    waveform = prepare_waveform(waveform, feature_config)
    features = extract_features(tf.convert_to_tensor(waveform), feature_config)[tf.newaxis]
    logits = model(features, training=False).numpy()[0]
    return tf.nn.softmax(logits).numpy()


def summarize_probabilities(probabilities: np.ndarray) -> dict[str, Any]:
    """Create the stable JSON-friendly inference result used by CLI and UI."""
    probabilities = np.asarray(probabilities, dtype=np.float32).reshape(-1)
    if len(probabilities) != len(LABELS) or not np.isfinite(probabilities).all():
        raise ProjectError("Model returned invalid class probabilities.")
    ranking = np.argsort(probabilities)[::-1]
    return {
        "predicted_label": LABELS[int(ranking[0])],
        "confidence": float(probabilities[ranking[0]]),
        "top_3": [
            {"label": LABELS[int(index)], "probability": float(probabilities[index])}
            for index in ranking[:3]
        ],
    }


def predict_file(
    audio_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    audio_path, model_path, config_path = map(Path, (audio_path, model_path, config_path))
    if not audio_path.exists():
        raise ProjectError(f"Audio file does not exist: {audio_path}")
    model, config = load_inference_artifacts(model_path, config_path)
    waveform, _ = load_audio(audio_path, config.features)
    probabilities = predict_probabilities(waveform, model, config.features)
    result = {
        "audio_path": str(audio_path.resolve()),
        **summarize_probabilities(probabilities),
    }
    if output_json is not None:
        write_json(output_json, result)
    return result
