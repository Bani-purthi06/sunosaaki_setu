"""WebSocket server for the Exotel Voicebot applet.

    python -m voice.server

Settings (environment variables or a .env file, see .env.example):
    VOICE_USER, VOICE_PASSWORD        basic-auth login that Exotel must send
    GOOGLE_APPLICATION_CREDENTIALS    Google Cloud service-account key file
    VOICE_HOST, VOICE_PORT            default 127.0.0.1:8000
    VOICE_SILENCE_THRESHOLD           default 500

Exotel needs a public wss:// address, for example through a tunnel:
    wss://USER:PASSWORD@your-host/exotel
"""
from __future__ import annotations

import base64
import json
import logging
import os
import secrets
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from voice.call import CallSession

LOGGER = logging.getLogger(__name__)


def _authorised(header: str, user: str, password: str) -> bool:
    expected = "Basic " + base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    return secrets.compare_digest(header.encode("utf-8"), expected.encode("utf-8"))


def create_app(triage, transcribe, reply_audio, user: str, password: str, threshold: float = 500.0) -> FastAPI:
    if not user or not password:
        raise ValueError("VOICE_USER and VOICE_PASSWORD must be set.")
    app = FastAPI(title="Suno Sakhi voice server", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/exotel")
    async def exotel(socket: WebSocket) -> None:
        if not _authorised(socket.headers.get("authorization", ""), user, password):
            await socket.close(code=1008)
            return
        await socket.accept()
        session = CallSession(socket.send_json, triage, transcribe, reply_audio, threshold)
        try:
            while not session.finished:
                try:
                    await session.handle(json.loads(await socket.receive_text()))
                except (KeyError, TypeError, ValueError) as error:
                    LOGGER.warning("Ignored a malformed message: %s", type(error).__name__)
            await socket.close()
        except WebSocketDisconnect:
            LOGGER.info("Call disconnected.")

    return app


def main() -> None:
    import uvicorn
    from dotenv import load_dotenv

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    load_dotenv(root / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    from src.triage import Triage
    from voice.speech import GoogleSpeechToText, GoogleTextToSpeech, ReplyAudio

    user, password = os.getenv("VOICE_USER", ""), os.getenv("VOICE_PASSWORD", "")
    if not user or not password:
        raise SystemExit("Set VOICE_USER and VOICE_PASSWORD (copy .env.example to .env).")
    triage = Triage()
    LOGGER.info("Using model %s", triage.model_name)
    reply_audio = ReplyAudio(GoogleTextToSpeech())
    reply_audio.prepare()
    app = create_app(triage, GoogleSpeechToText(), reply_audio, user, password,
                     float(os.getenv("VOICE_SILENCE_THRESHOLD", "500")))
    uvicorn.run(app, host=os.getenv("VOICE_HOST", "127.0.0.1"), port=int(os.getenv("VOICE_PORT", "8000")))


if __name__ == "__main__":
    main()
