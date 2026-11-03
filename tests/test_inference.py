from io import BytesIO

import numpy as np
import soundfile as sf

from fdl_speech_commands.config import FeatureConfig
from fdl_speech_commands.constants import LABELS
from fdl_speech_commands.inference import (
    load_audio,
    prepare_waveform,
    summarize_probabilities,
)


def test_prepare_waveform_pads_and_truncates_to_one_clip() -> None:
    config = FeatureConfig(clip_samples=8)
    short = prepare_waveform(np.array([0.1, 0.2], dtype=np.float32), config)
    long = prepare_waveform(np.arange(12, dtype=np.float32), config)

    np.testing.assert_allclose(short, [0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(long, np.arange(8, dtype=np.float32))


def test_load_audio_accepts_in_memory_recording_and_resamples() -> None:
    sample_rate = 8_000
    duration = 0.5
    time = np.arange(int(sample_rate * duration)) / sample_rate
    samples = (0.2 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    recording = BytesIO()
    sf.write(recording, samples, sample_rate, format="WAV")
    recording.seek(0)

    waveform, decoded_duration = load_audio(recording, FeatureConfig())

    assert waveform.shape == (16_000,)
    assert decoded_duration == duration
    assert np.max(np.abs(waveform[:8_000])) > 0.1
    np.testing.assert_allclose(waveform[8_010:], 0.0, atol=1e-6)


def test_probability_summary_preserves_the_top_three_ranking() -> None:
    probabilities = np.linspace(0.01, 0.12, len(LABELS), dtype=np.float32)
    result = summarize_probabilities(probabilities)

    assert result["predicted_label"] == LABELS[-1]
    assert [item["label"] for item in result["top_3"]] == list(LABELS[-1:-4:-1])
    assert result["confidence"] == float(probabilities[-1])
