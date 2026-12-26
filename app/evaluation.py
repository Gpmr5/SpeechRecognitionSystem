"""Evaluate models and VAD settings on the same reference transcripts."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

from app.transcription import RATE, load_model, load_wav, transcribe_audio


@dataclass(frozen=True)
class Case:
    id: str
    audio: Path
    reference: str
    category: str
    speaker: str


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text.casefold())
    return re.findall(r"[^\W_]+", normalized)


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for index, expected in enumerate(reference, 1):
        current = [index]
        for column, actual in enumerate(hypothesis, 1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (expected != actual),
            ))
        previous = current
    return previous[-1]


def load_cases(manifest: Path) -> list[Case]:
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Үнэлгээний manifest нь хоосон бус JSON жагсаалт байна.")
    cases = []
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field].strip()
            for field in ("id", "audio", "reference", "category", "speaker")
        ):
            raise ValueError("Бичлэг бүрд id, audio, reference, category, speaker шаардлагатай.")
        if row["id"] in ids or not words(row["reference"]):
            raise ValueError(f"Давхардсан ID эсвэл үггүй лавлагаа байна ({row['id']}).")
        ids.add(row["id"])
        cases.append(Case(
            id=row["id"], audio=manifest.parent / row["audio"], reference=row["reference"],
            category=row["category"], speaker=row["speaker"],
        ))
    return cases


def percentage(errors: int, count: int) -> float:
    return round(100 * errors / count, 2)


def summarize(results: list[dict]) -> dict:
    reference_words = sum(row["reference_words"] for row in results)
    word_errors = sum(row["word_errors"] for row in results)
    duration = sum(row["audio_seconds"] for row in results)
    elapsed = sum(row["recognition_seconds"] for row in results)
    return {
        "clips": len(results), "reference_words": reference_words, "word_errors": word_errors,
        "wer_percent": percentage(word_errors, reference_words),
        "audio_seconds": round(duration, 3), "recognition_seconds": round(elapsed, 3),
        "real_time_factor": round(elapsed / duration, 3),
    }


def evaluate(manifest: Path, model_names: list[str]) -> dict:
    cases = load_cases(manifest)
    audio_cases = [(case, load_wav(case.audio)) for case in cases]
    categories = sorted({case.category for case in cases})
    runs = []
    for name in dict.fromkeys(model_names):
        started = perf_counter()
        model = load_model(name)
        load_seconds = round(perf_counter() - started, 3)
        for vad in (True, False):
            # Warm up both paths before timing results. This also initializes Silero for VAD.
            transcribe_audio(audio_cases[0][1], model, "mn", vad=vad)
            results = []
            for case, audio in audio_cases:
                started = perf_counter()
                transcript = transcribe_audio(audio, model, "mn", vad=vad)
                elapsed = perf_counter() - started
                reference = words(case.reference)
                errors = edit_distance(reference, words(transcript["text"]))
                results.append({
                    "id": case.id, "category": case.category, "speaker": case.speaker,
                    "reference_words": len(reference), "word_errors": errors,
                    "wer_percent": percentage(errors, len(reference)),
                    "audio_seconds": len(audio) / RATE, "recognition_seconds": elapsed,
                    "status": transcript["status"], "hypothesis": transcript["text"],
                })
            summary = summarize(results)
            by_category = {
                category: summarize([row for row in results if row["category"] == category])
                for category in categories
            }
            for row in results:
                row["recognition_seconds"] = round(row["recognition_seconds"], 3)
                row["audio_seconds"] = round(row["audio_seconds"], 3)
            runs.append({
                "model": name, "vad": vad, "model_load_seconds": load_seconds,
                "summary": summary, "by_category": by_category, "cases": results,
            })
        del model
    return {"language": "mn", "device": "cpu", "compute_type": "int8", "runs": runs}
