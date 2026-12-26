from app.evaluation import edit_distance, summarize, words


def test_mongolian_word_error_rate_and_micro_average():
    assert words("ӨНӨӨДӨР, API!") == ["өнөөдөр", "api"]
    assert edit_distance(words("төсөл дууссан байна"), words("систем дууссан сайн байна")) == 2
    assert edit_distance(words("монгол хэл"), []) == 2
    rows = [
        {"reference_words": 2, "word_errors": 3, "audio_seconds": 2.0, "recognition_seconds": 1.0},
        {"reference_words": 6, "word_errors": 1, "audio_seconds": 8.0, "recognition_seconds": 3.0},
    ]
    summary = summarize(rows)
    assert summary["wer_percent"] == 50.0
    assert summary["real_time_factor"] == 0.4


def test_evaluate_runs_both_vad_modes_for_each_model(tmp_path, monkeypatch):
    import json

    from app import evaluation

    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps([
        {"id": "mn", "audio": "mn.wav", "reference": "монгол хэл",
         "category": "clean", "speaker": "test"},
    ]))
    models = []
    calls = []

    def model(name):
        models.append(name)
        return name

    def run(audio, name, language, *, vad):
        assert len(audio) == 16000
        assert language == "mn"
        calls.append((name, vad))
        return {"text": "монгол хэл" if vad else "", "status": "ok" if vad else "no_speech"}

    monkeypatch.setattr(evaluation, "load_wav", lambda file: [0] * 16000)
    monkeypatch.setattr(evaluation, "load_model", model)
    monkeypatch.setattr(evaluation, "transcribe_audio", run)
    result = evaluation.evaluate(manifest, ["base", "small"])
    assert models == ["base", "small"]
    assert len(calls) == 8  # Each mode gets one untimed warmup and one measured call.
    assert [row["summary"]["wer_percent"] for row in result["runs"]] == [0, 100, 0, 100]
