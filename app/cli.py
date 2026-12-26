import argparse
import json
from pathlib import Path

from faster_whisper.utils import download_model

from app.evaluation import evaluate
from app.transcription import transcribe


def main() -> None:
    parser = argparse.ArgumentParser(description="JARVIS Project 09 · Аудиог текст болгох")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Олон хэлний Whisper загварыг кэшд татах")
    prepare.add_argument("--model", choices=("tiny", "base", "small", "medium", "large-v3"), default="base")
    stt = commands.add_parser("transcribe", help="PCM WAV бичлэгийг локал таних")
    stt.add_argument("audio", type=Path)
    stt.add_argument("--model", default="base", help="Татсан загварын нэр эсвэл локал хавтас")
    stt.add_argument("--language", choices=("mn", "en", "auto"), default="mn")
    stt.add_argument("--no-vad", action="store_true")
    stt.add_argument("--json", action="store_true", help="Текст, дуутай хэсгийн хугацааг JSON-оор буцаах")
    benchmark = commands.add_parser("evaluate", help="Ижил бичлэгээр загвар, VAD горимуудыг харьцуулах")
    benchmark.add_argument("manifest", type=Path)
    benchmark.add_argument("--models", nargs="+", default=["base", "small"])
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            print(download_model(args.model))
            return
        if args.command == "evaluate":
            print(json.dumps(evaluate(args.manifest, args.models), ensure_ascii=False, indent=2))
            return
        result = transcribe(args.audio, args.model, args.language, vad=not args.no_vad)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"Алдаа: {error}\n")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["text"] or "Танигдах яриа олдсонгүй.")


if __name__ == "__main__":
    main()
