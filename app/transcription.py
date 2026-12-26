import math
from pathlib import Path

import av
import numpy as np
from av.error import FFmpegError
from faster_whisper import WhisperModel


RATE = 16_000
MAX_SECONDS = 60
MAX_BYTES = 25 * 1024 * 1024
PCM_CODECS = {"pcm_u8", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le", "pcm_f64le"}


class AudioError(ValueError):
    pass


def load_wav(path: Path):
    if path.suffix.lower() != ".wav":
        raise AudioError("PCM WAV (.wav) файл сонгоно уу.")
    if not path.is_file():
        raise AudioError("Аудио файл олдсонгүй.")
    if path.stat().st_size > MAX_BYTES:
        raise AudioError("Файлын хэмжээ 25 MiB-аас хэтэрсэн байна.")
    try:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        chunks = []
        length = 0
        with av.open(str(path), mode="r", format="wav") as container:
            if len(container.streams.audio) != 1:
                raise AudioError("Нэг аудио урсгалтай WAV файл шаардлагатай.")
            stream = container.streams.audio[0]
            if stream.codec_context.name not in PCM_CODECS or stream.codec_context.channels not in (1, 2):
                raise AudioError("Нэг эсвэл хоёр сувагтай PCM WAV шаардлагатай.")
            if stream.duration is not None and stream.time_base and stream.duration * stream.time_base > MAX_SECONDS:
                raise AudioError("Аудио 60 секундээс хэтэрсэн байна.")
            for frame in container.decode(stream):
                for chunk in resampler.resample(frame):
                    length += chunk.samples
                    if length > MAX_SECONDS * RATE:
                        raise AudioError("Боловсруулсан аудио 60 секундээс хэтэрсэн байна.")
                    chunks.append(chunk.to_ndarray().ravel())
        chunks.extend(chunk.to_ndarray().ravel() for chunk in resampler.resample(None))
        if not chunks:
            raise AudioError("WAV файлд таних аудио алга.")
        audio = np.concatenate(chunks).astype(np.float32) / 32768.0
    except FFmpegError as error:
        raise AudioError("WAV файлыг унших боломжгүй.") from error
    if not 0 < len(audio) <= MAX_SECONDS * RATE:
        raise AudioError("Боловсруулсан аудио 60 секундийн хязгаарт багтах ёстой.")
    return audio


def load_model(model_name: str):
    project_model = Path(".models") / model_name
    if model_name in {"tiny", "base", "small", "medium", "large-v3"} and (project_model / "model.bin").is_file():
        model_name = str(project_model.resolve())
    return WhisperModel(model_name, device="cpu", compute_type="int8", local_files_only=True, cpu_threads=4)


def transcribe(path: Path, model_name: str = "base", language: str = "mn", *, vad: bool = True) -> dict:
    audio = load_wav(path)
    return transcribe_audio(audio, load_model(model_name), language, vad=vad)


def transcribe_audio(audio, model, language: str, *, vad: bool) -> dict:
    segments, info = model.transcribe(
        audio,
        language=None if language == "auto" else language,
        task="transcribe",
        vad_filter=vad,
        vad_parameters={"min_silence_duration_ms": 500} if vad else None,
        condition_on_previous_text=False,
    )
    duration = round(len(audio) / RATE, 3)
    items = []
    for segment in segments:
        if text := segment.text.strip():
            # Whisper works with padded windows; keep exported offsets inside the input audio.
            start = min(duration, max(0.0, round(segment.start, 3)))
            end = min(duration, max(start, round(segment.end, 3)))
            items.append({"start": start, "end": end, "text": text})
    probability = info.language_probability
    return {
        "status": "ok" if items else "no_speech",
        "language": info.language,
        "language_probability": round(probability, 4) if language == "auto" and math.isfinite(probability) else None,
        "duration_seconds": duration,
        "vad": vad,
        "speech_seconds": round(info.duration_after_vad, 3) if vad else None,
        "text": " ".join(item["text"] for item in items),
        "segments": items,
    }
