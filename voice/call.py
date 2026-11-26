"""Conversation logic for one phone call (Exotel Voicebot applet events)."""
from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import Awaitable, Callable

from voice.audio import UtteranceDetector, chunks, duration_seconds

LOGGER = logging.getLogger(__name__)
LANGUAGE_KEYS = {"1": "hi", "2": "mr"}
SUPPORTED_RATES = (8000, 16000, 24000)
MARK_GRACE_SECONDS = 2.0


class CallSession:
    """Half-duplex dialogue: the caller is ignored while the assistant speaks.

    Caller words and phone numbers are never logged or saved.
    """

    def __init__(self, send: Callable[[dict], Awaitable[None]], triage, transcribe, reply_audio,
                 threshold: float = 500.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.send = send
        self.triage = triage
        self.transcribe = transcribe
        self.reply_audio = reply_audio
        self.threshold = threshold
        self.clock = clock
        self.stream_sid = ""
        self.rate = 8000
        self.language = "hi"
        self.detector = UtteranceDetector(self.rate, threshold)
        self.speaking_mark: str | None = None
        self.speaking_deadline = 0.0
        self.marks_sent = 0
        self.failures = 0
        self.finished = False

    async def handle(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "start":
            await self._start(event)
        elif kind == "media" and self.stream_sid:
            await self._media(event["media"]["payload"])
        elif kind == "dtmf" and self.stream_sid:
            await self._dtmf(str(event["dtmf"].get("digit", "")))
        elif kind == "mark":
            if event.get("mark", {}).get("name") == self.speaking_mark:
                self._stop_speaking()
        elif kind == "stop":
            self.finished = True

    async def _start(self, event: dict) -> None:
        start = event.get("start", {})
        self.stream_sid = event.get("stream_sid") or start["stream_sid"]
        rate = int(start.get("media_format", {}).get("sample_rate", 8000))
        if rate not in SUPPORTED_RATES:
            raise ValueError(f"Unsupported sample rate: {rate}")
        self.rate = rate
        self.detector = UtteranceDetector(rate, self.threshold)
        await self._say(("hi", "greeting"), ("mr", "greeting"))

    async def _dtmf(self, digit: str) -> None:
        if digit not in LANGUAGE_KEYS:
            return
        self.language = LANGUAGE_KEYS[digit]
        if self.speaking_mark:  # the caller interrupted: drop the queued audio
            await self.send({"event": "clear", "stream_sid": self.stream_sid})
        await self._say((self.language, "ask"))

    async def _media(self, payload: str) -> None:
        if self.speaking_mark:
            if self.clock() < self.speaking_deadline:
                return
            self._stop_speaking()  # Exotel's mark never arrived
        utterance = self.detector.feed(base64.b64decode(payload))
        if utterance is not None:
            await self._answer(utterance)

    async def _answer(self, utterance: bytes) -> None:
        language = self.language
        try:
            text = await asyncio.to_thread(self.transcribe, utterance, self.rate, language)
            if not text:
                await self._retry()
                return
            decision = await asyncio.to_thread(self.triage, text)
        except ValueError:  # nothing usable left after cleaning
            await self._retry()
            return
        except Exception as error:  # a failed service must never leave the caller in silence
            LOGGER.error("Could not answer: %s", type(error).__name__)
            await self._say((language, "error"))
            return
        self.failures = 0
        LOGGER.info("Decision: %s (model: %s, rules: %s)", decision.label, decision.model_label,
                    ",".join(decision.reasons) or "none")
        await self._say((language, decision.label), (language, "more"))

    async def _retry(self) -> None:
        self.failures += 1
        await self._say((self.language, "retry" if self.failures < 3 else "error"))

    async def _say(self, *items: tuple[str, str]) -> None:
        try:
            pcm = b"".join([await asyncio.to_thread(self.reply_audio, language, key, self.rate)
                            for language, key in items])
        except Exception as error:
            LOGGER.error("Could not create reply audio: %s", type(error).__name__)
            self.finished = True  # closing lets the Exotel call flow move to its fallback applet
            return
        self.detector.reset()
        for chunk in chunks(pcm):
            await self.send({"event": "media", "stream_sid": self.stream_sid,
                             "media": {"payload": base64.b64encode(chunk).decode("ascii")}})
        self.marks_sent += 1
        self.speaking_mark = f"reply-{self.marks_sent}"
        self.speaking_deadline = self.clock() + duration_seconds(pcm, self.rate) + MARK_GRACE_SECONDS
        await self.send({"event": "mark", "stream_sid": self.stream_sid, "mark": {"name": self.speaking_mark}})

    def _stop_speaking(self) -> None:
        self.speaking_mark = None
        self.detector.reset()
