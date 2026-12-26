"""Loopback HTTP server for microphone recording and local transcription."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from threading import Lock

import numpy as np
from faster_whisper.vad import get_speech_timestamps

from app.transcription import RATE, load_model, transcribe_audio


VAD_BLOCK = 8192
MAX_RECORDING_SECONDS = 30
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/microphone.js": ("microphone.js", "text/javascript; charset=utf-8"),
    "/capture.js": ("capture.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


def decode_pcm(body: bytes):
    return np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768


def has_recent_speech(audio) -> bool:
    start_of_block = max(0, len(audio) - VAD_BLOCK)
    segments = get_speech_timestamps(audio, min_speech_duration_ms=100, speech_pad_ms=0)
    return any(
        span["end"] - max(span["start"], start_of_block) >= RATE * 0.064
        for span in segments
    )


class MicrophoneServer(ThreadingHTTPServer):
    def __init__(self, port: int, model_name: str):
        super().__init__(("127.0.0.1", port), MicrophoneHandler)
        self.model_name = model_name
        self.model = None
        self.transcription_lock = Lock()

    def recognize(self, audio, language: str):
        if not get_speech_timestamps(audio, min_speech_duration_ms=100):
            return {"status": "no_speech", "text": ""}
        with self.transcription_lock:
            if self.model is None:
                self.model = load_model(self.model_name)
            return transcribe_audio(audio, self.model, language, vad=True)


class MicrophoneHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(8)
        super().setup()

    def local_request(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and origin in {None, f"http://{host}"}

    def send_body(self, status: int, data: bytes, content_type: str):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The browser can cancel a request while inference finishes.

    def send_json(self, status: int, result: dict):
        self.send_body(status, json.dumps(result, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if not self.local_request():
            self.send_json(403, {"error": "Локал хаягаар нээнэ үү."})
            return
        asset = STATIC.get(self.path)
        if asset is None:
            self.send_json(404, {"error": "Хуудас олдсонгүй."})
            return
        name, content_type = asset
        data = files("app").joinpath("web", name).read_bytes()
        self.send_body(200, data, content_type)

    def do_POST(self):
        if not self.local_request():
            self.send_json(403, {"error": "Локал хаягаар нээнэ үү."})
            return
        language = {"mn": "mn", "en": "en"}.get(self.path.removeprefix("/api/transcribe/"))
        vad = self.path == "/api/vad"
        if not vad and (not self.path.startswith("/api/transcribe/") or language is None):
            self.send_json(404, {"error": "Үйлдэл олдсонгүй."})
            return
        if self.headers.get_content_type() != "application/octet-stream":
            self.send_json(415, {"error": "PCM аудио шаардлагатай."})
            return
        raw_length = self.headers.get("Content-Length", "")
        limit = 2 * (2 * VAD_BLOCK if vad else RATE * MAX_RECORDING_SECONDS)
        if not raw_length.isascii() or not raw_length.isdecimal() or len(raw_length) > 8:
            self.send_json(400, {"error": "Аудионы хэмжээ буруу байна."})
            return
        length = int(raw_length)
        if length > limit:
            self.send_json(413, {"error": "Бичлэгийн хэмжээ хязгаараас хэтэрсэн."})
            return
        if length < 2 or length % 2:
            self.send_json(400, {"error": "PCM аудио дутуу байна."})
            return

        try:
            body = self.rfile.read(length)
        except (TimeoutError, ConnectionError):
            self.send_json(408, {"error": "Бичлэг хугацаандаа ирсэнгүй."})
            return
        if len(body) != length:
            self.send_json(400, {"error": "PCM аудио дутуу байна."})
            return

        audio = decode_pcm(body)
        try:
            result = {"speech": has_recent_speech(audio)} if vad else self.server.recognize(audio, language)
        except (ValueError, OSError, RuntimeError):
            self.send_json(503, {"error": "Яриа таних үйлчилгээ түр ажиллахгүй байна. Локал загварын тохиргоогоо шалгана уу."})
            return
        self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser(description="JARVIS микрофоны дэлгэц")
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--model", default="base")
    args = parser.parse_args()
    try:
        with MicrophoneServer(args.port, args.model) as server:
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
