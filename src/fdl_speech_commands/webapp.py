from __future__ import annotations

import hashlib
import json
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from fdl_speech_commands.constants import LABELS, TARGET_WORDS
from fdl_speech_commands.inference import (
    load_audio,
    load_inference_artifacts,
    predict_probabilities,
    summarize_probabilities,
)
from fdl_speech_commands.utils import ProjectError

DISPLAY_LABELS = {
    "_silence_": "silence",
    "_unknown_": "unknown",
}


def display_label(label: str) -> str:
    return DISPLAY_LABELS.get(label, label)


@st.cache_resource(show_spinner=False)
def cached_inference_artifacts() -> tuple[Any, Any]:
    """Keep the TensorFlow model in memory between Streamlit reruns."""
    return load_inference_artifacts()


def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">FOUNDATIONS OF DEEP LEARNING · OFFLINE DEMO</div>
          <h1>Speech Commands Lab</h1>
          <p>Registra o carica una parola e osserva come risponde il modello CRNN.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    commands = "".join(f'<span class="command-chip">{word}</span>' for word in TARGET_WORDS)
    st.markdown(f'<div class="command-row">{commands}</div>', unsafe_allow_html=True)


def render_source_picker() -> tuple[bytes | None, str, str]:
    st.markdown("### 1. Scegli l'audio")
    mode = st.radio(
        "Sorgente audio",
        ("Registra dal microfono", "Carica un file"),
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "Registra dal microfono":
        source = st.audio_input(
            "Pronuncia una singola parola inglese",
            sample_rate=16_000,
            help="Consenti al browser di usare il microfono, poi registra circa un secondo.",
        )
        if source is None:
            return None, "", "audio/wav"
        return source.getvalue(), "registrazione.wav", "audio/wav"

    source = st.file_uploader(
        "Trascina qui un file audio",
        type=("wav", "flac", "ogg", "mp3"),
        help="Formati supportati: WAV, FLAC, OGG e MP3 (massimo 20 MB).",
    )
    if source is None:
        return None, "", "audio/wav"
    audio_bytes = source.getvalue()
    if len(audio_bytes) > 20 * 2**20:
        st.error("Il file supera il limite di 20 MB.")
        return None, "", "audio/wav"
    return audio_bytes, source.name, source.type or "audio/wav"


def render_prediction(result: dict[str, Any]) -> None:
    summary = result["summary"]
    probabilities = np.asarray(result["probabilities"])
    waveform = np.asarray(result["waveform"])
    duration = float(result["duration_seconds"])

    st.markdown("### 2. Risultato")
    predicted = display_label(summary["predicted_label"])
    metric_prediction, metric_confidence, metric_duration = st.columns(3)
    metric_prediction.metric("Predizione", predicted.upper())
    metric_confidence.metric("Confidenza", f"{summary['confidence']:.1%}")
    metric_duration.metric("Audio ricevuto", f"{duration:.2f} s")

    if duration > 1.05:
        st.warning("L'audio supera un secondo: il modello ha analizzato soltanto il primo secondo.")
    elif duration < 0.35:
        st.warning("La registrazione è molto breve: prova a scandire la parola più chiaramente.")

    rms = float(np.sqrt(np.mean(np.square(waveform))))
    if rms < 0.001:
        st.info("Il segnale è molto debole: avvicinati al microfono o aumenta il volume.")

    left, right = st.columns((1, 1.35), gap="large")
    with left:
        st.markdown("#### Prime tre ipotesi")
        for index, item in enumerate(summary["top_3"], start=1):
            label = display_label(item["label"])
            probability = float(item["probability"])
            st.markdown(f"**{index}. {label}** · {probability:.1%}")
            st.progress(probability)

    with right:
        st.markdown("#### Distribuzione sulle 12 classi")
        probability_table = pd.DataFrame(
            {
                "classe": [display_label(label) for label in LABELS],
                "probabilità": probabilities,
            }
        ).sort_values("probabilità", ascending=False)
        st.bar_chart(
            probability_table,
            x="classe",
            y="probabilità",
            color="#4f7cff",
            height=330,
        )

    with st.expander("Ispeziona il segnale e i valori completi"):
        sample_indices = np.linspace(0, len(waveform) - 1, 500, dtype=int)
        waveform_table = pd.DataFrame(
            {
                "tempo (s)": sample_indices / 16_000,
                "ampiezza": waveform[sample_indices],
            }
        )
        st.line_chart(
            waveform_table,
            x="tempo (s)",
            y="ampiezza",
            color="#4f7cff",
            height=220,
        )
        st.dataframe(
            probability_table.assign(
                probabilità=probability_table["probabilità"].map(lambda value: f"{value:.6f}")
            ),
            hide_index=True,
        )

    export = {
        "audio_name": result["audio_name"],
        "duration_seconds": duration,
        **summary,
        "probabilities": {
            label: float(probability) for label, probability in zip(LABELS, probabilities, strict=True)
        },
    }
    st.download_button(
        "Scarica risultato JSON",
        data=json.dumps(export, indent=2),
        file_name="speech_command_prediction.json",
        mime="application/json",
    )


def render_app() -> None:
    st.set_page_config(
        page_title="Speech Commands Lab",
        page_icon="🎙️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        .stApp { background: #f6f8fc; }
        header[data-testid="stHeader"] { background: transparent; }
        div[data-testid="stToolbar"] { visibility: hidden; }
        .block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 4rem; }
        .hero {
            padding: 2.4rem 2.6rem;
            border-radius: 24px;
            color: white;
            background:
                radial-gradient(circle at 88% 18%, rgba(119, 216, 255, .34), transparent 27%),
                linear-gradient(125deg, #16213f 0%, #273f82 58%, #4f7cff 100%);
            box-shadow: 0 18px 48px rgba(31, 55, 110, .18);
        }
        .hero h1 { margin: .3rem 0 .4rem; font-size: clamp(2.25rem, 5vw, 4rem); }
        .hero p { margin: 0; max-width: 680px; color: #e3eaff; font-size: 1.15rem; }
        .eyebrow { color: #a9dfff; font-size: .76rem; font-weight: 750; letter-spacing: .14em; }
        .command-row { display: flex; flex-wrap: wrap; gap: .5rem; margin: 1.1rem 0 2.25rem; }
        .command-chip {
            padding: .38rem .72rem;
            border: 1px solid #dce3f3;
            border-radius: 999px;
            color: #304269;
            background: white;
            font: 600 .84rem/1 sans-serif;
        }
        div[data-testid="stMetric"] {
            padding: 1rem 1.15rem;
            border: 1px solid #e0e6f2;
            border-radius: 16px;
            background: white;
        }
        div[data-testid="stAudioInput"], div[data-testid="stFileUploader"] {
            padding: .7rem;
            border-radius: 16px;
            background: white;
        }
        div[data-testid="stProgress"] > div > div { background-color: #4f7cff; }
        h3 { color: #1c2b4d; margin-top: 1.5rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    render_header()
    audio_bytes, audio_name, audio_mime = render_source_picker()

    if audio_bytes is None:
        st.info("Registra una parola oppure carica un file per iniziare. Tutto resta sul computer.")
        return

    st.audio(audio_bytes, format=audio_mime)
    source_id = hashlib.sha256(audio_bytes).hexdigest()
    analyze = st.button("Analizza audio", type="primary", width="stretch")

    if analyze:
        try:
            with st.spinner("Caricamento del modello e analisi in corso…"):
                model, config = cached_inference_artifacts()
                waveform, duration = load_audio(BytesIO(audio_bytes), config.features)
                probabilities = predict_probabilities(waveform, model, config.features)
                summary = summarize_probabilities(probabilities)
            st.session_state["prediction"] = {
                "source_id": source_id,
                "audio_name": audio_name,
                "waveform": waveform,
                "duration_seconds": duration,
                "probabilities": probabilities,
                "summary": summary,
            }
        except (ProjectError, RuntimeError, ValueError) as error:
            st.error(f"Non è stato possibile analizzare l'audio: {error}")

    result = st.session_state.get("prediction")
    if result is not None and result["source_id"] == source_id:
        render_prediction(result)

    st.caption(
        "Modello E05 CRNN · Google Speech Commands v0.01 · "
        "16 kHz mono · inferenza completamente locale"
    )


if __name__ == "__main__":
    render_app()
