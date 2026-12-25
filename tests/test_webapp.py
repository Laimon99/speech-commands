from streamlit.testing.v1 import AppTest

from fdl_speech_commands.constants import PROJECT_ROOT


def test_local_upload_and_inference() -> None:
    script = PROJECT_ROOT / "src/fdl_speech_commands/webapp.py"
    clip = PROJECT_ROOT / "artifacts/demo/stop_scv1-027920.wav"
    app = AppTest.from_file(str(script), default_timeout=90).run()
    assert not app.exception
    assert len(app.get("audio_input")) == 1
    app.radio[0].set_value("Carica un file").run()
    app.file_uploader[0].upload(clip.name, clip.read_bytes(), "audio/wav").run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    result = app.session_state["prediction"]["summary"]
    assert result["predicted_label"] == "stop"
    assert round(result["confidence"] * 100, 1) == 99.5
