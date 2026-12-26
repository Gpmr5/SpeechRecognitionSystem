import numpy as np

from app import microphone


def test_recent_vad_ignores_speech_only_in_previous_block(monkeypatch):
    audio = np.zeros(2 * microphone.VAD_BLOCK, dtype=np.float32)
    monkeypatch.setattr(microphone, "get_speech_timestamps", lambda *a, **kw: [{"start": 0, "end": 5000}])
    assert not microphone.has_recent_speech(audio)
    monkeypatch.setattr(microphone, "get_speech_timestamps", lambda *a, **kw: [{"start": 8000, "end": 10000}])
    assert microphone.has_recent_speech(audio)


def test_silent_microphone_request_does_not_load_whisper():
    with microphone.MicrophoneServer(0, "base") as server:
        result = server.recognize(microphone.decode_pcm(bytes(16000 * 2)), "mn")
        assert result == {"status": "no_speech", "text": ""}
        assert server.model is None
