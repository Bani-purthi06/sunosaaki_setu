import asyncio
import base64

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.triage import Decision
from voice.audio import CHUNK_BYTES, UtteranceDetector, chunks
from voice.call import CallSession
from voice.server import create_app
from voice.speech import ReplyAudio, load_replies


def tone(ms, amplitude=3000, rate=8000):
    return np.full(rate * ms // 1000, amplitude, dtype="<i2").tobytes()


def media(pcm):
    return {"event": "media", "media": {"payload": base64.b64encode(pcm).decode()}}


START = {"event": "start", "stream_sid": "s1", "start": {"media_format": {"sample_rate": "8000"}}}
SPEECH = tone(600) + tone(1000, 0)


def emergency(text):
    return Decision("emergency", "emergency", {})


def make_session(transcribe=lambda pcm, rate, lang: "help", triage=emergency, clock=lambda: 0.0):
    sent, spoken = [], []

    async def send(message):
        sent.append(message)

    def reply_audio(language, key, rate):
        spoken.append((language, key))
        return b"\x01\x00" * 100

    return CallSession(send, triage, transcribe, reply_audio, clock=clock), sent, spoken


def run(session, *events):
    async def go():
        for event in events:
            await session.handle(event)

    asyncio.run(go())


def finish_speaking(session):
    return {"event": "mark", "mark": {"name": session.speaking_mark}}


def test_detector_returns_one_utterance():
    detector = UtteranceDetector()
    assert detector.feed(tone(500, 0)) is None
    assert detector.feed(tone(600)) is None
    utterance = detector.feed(tone(1000, 0))
    assert utterance is not None and len(utterance) >= len(tone(600))


def test_detector_ignores_clicks():
    assert UtteranceDetector().feed(tone(60) + tone(1500, 0)) is None


def test_chunks_meet_exotel_size_rules():
    parts = list(chunks(b"\x01" * 7000))
    assert [len(part) for part in parts] == [CHUNK_BYTES] * 3
    assert CHUNK_BYTES % 320 == 0


def test_every_language_has_every_reply():
    replies = load_replies()
    assert set(replies) == {"hi", "mr"}
    assert set(replies["hi"]) == set(replies["mr"])
    for texts in replies.values():
        assert {"general_guidance", "prompt_assessment", "emergency", "retry", "error"} <= set(texts)
        for key in ("general_guidance", "prompt_assessment", "emergency", "retry", "error"):
            assert "108" in texts[key]


def test_greeting_then_marathi_then_answer():
    heard = []
    session, sent, spoken = make_session(transcribe=lambda pcm, rate, lang: heard.append(lang) or "help")
    run(session, START)
    assert spoken == [("hi", "greeting"), ("mr", "greeting")]
    assert sent[-1]["event"] == "mark"
    run(session, {"event": "dtmf", "dtmf": {"digit": "2"}})
    assert any(message["event"] == "clear" for message in sent)
    run(session, finish_speaking(session), media(SPEECH))
    assert heard == ["mr"]
    assert spoken[-2:] == [("mr", "emergency"), ("mr", "more")]


def test_caller_audio_is_ignored_while_assistant_speaks():
    session, _, spoken = make_session()
    run(session, START, media(SPEECH))
    assert spoken[-1] == ("mr", "greeting")


def test_missing_mark_does_not_leave_the_call_deaf():
    now = [0.0]
    session, _, spoken = make_session(clock=lambda: now[0])
    run(session, START)
    now[0] = 60.0
    run(session, media(SPEECH))
    assert ("hi", "emergency") in spoken


def test_silent_transcript_retries_then_gives_up_safely():
    session, _, spoken = make_session(transcribe=lambda *args: "")
    run(session, START)
    for _ in range(3):
        run(session, finish_speaking(session), media(SPEECH))
    assert [key for _, key in spoken[2:]] == ["retry", "retry", "error"]


def test_service_failure_plays_error_reply():
    def broken(*args):
        raise RuntimeError("network down")

    session, _, spoken = make_session(transcribe=broken)
    run(session, START)
    run(session, finish_speaking(session), media(SPEECH))
    assert spoken[-1] == ("hi", "error")


def test_reply_audio_is_synthesised_once(tmp_path):
    calls = []
    audio = ReplyAudio(lambda *args: calls.append(args) or b"ab", {"hi": {"ask": "x"}}, tmp_path)
    assert audio("hi", "ask", 8000) == audio("hi", "ask", 8000) == b"ab"
    assert len(calls) == 1


def test_server_requires_login():
    app = create_app(emergency, lambda *a: "help", lambda *a: b"\x00\x00", "user", "secret")
    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/exotel"):
            pass
    header = {"Authorization": "Basic " + base64.b64encode(b"user:secret").decode()}
    with client.websocket_connect("/exotel", headers=header) as socket:
        socket.send_text("not json")
        socket.send_json(START)
        assert socket.receive_json()["event"] == "media"
        assert socket.receive_json()["event"] == "mark"
        socket.send_json({"event": "stop"})


def test_server_refuses_to_start_without_password():
    with pytest.raises(ValueError):
        create_app(emergency, None, None, "", "")
