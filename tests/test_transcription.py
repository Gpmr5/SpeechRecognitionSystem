from types import SimpleNamespace
import wave

import pytest

from app import transcription


def wav_file(tmp_path, *, frames=8000):
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\x00\x00\x00\x00" * frames)
    return path


def test_stereo_audio_is_resampled(tmp_path):
    samples = transcription.load_wav(wav_file(tmp_path))
    assert samples.shape == (16000,)
    assert samples.dtype.name == "float32"


def test_rejects_long_and_invalid_audio(tmp_path):
    path = wav_file(tmp_path, frames=8000 * 61)
    with pytest.raises(transcription.AudioError):
        transcription.load_wav(path)
    path.write_bytes(b"invalid")
    with pytest.raises(transcription.AudioError):
        transcription.load_wav(path)


def test_mongolian_and_timestamped_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def model(name, **options):
        assert name == "base"
        assert options["local_files_only"]
        assert options["device"] == "cpu"

        def run(samples, **settings):
            assert len(samples) == 16000
            assert settings["language"] == "mn"
            assert settings["vad_filter"]
            assert settings["task"] == "transcribe"
            return [SimpleNamespace(text=" Сайн байна уу. ", start=0.1, end=1.2)], SimpleNamespace(
                language="mn", language_probability=1.0, duration_after_vad=0.8
            )

        return SimpleNamespace(transcribe=run)

    monkeypatch.setattr(transcription, "WhisperModel", model)
    result = transcription.transcribe(wav_file(tmp_path))
    assert result["text"] == "Сайн байна уу."
    assert result["segments"] == [{"start": 0.1, "end": 1.0, "text": "Сайн байна уу."}]
    assert result["language_probability"] is None
    assert result["speech_seconds"] == 0.8
