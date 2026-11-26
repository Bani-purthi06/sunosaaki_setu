"""Google Cloud speech-to-text and text-to-speech.

Needs GOOGLE_APPLICATION_CREDENTIALS pointing to a service-account key file.
Fixed replies are synthesised once and cached in voice/cache/.
"""
from __future__ import annotations

import hashlib
import io
import wave
from pathlib import Path

import yaml

LANGUAGE_CODES = {"hi": "hi-IN", "mr": "mr-IN"}
REPLIES_PATH = Path(__file__).with_name("replies.yaml")
CACHE_DIR = Path(__file__).with_name("cache")


def load_replies(path: Path = REPLIES_PATH) -> dict[str, dict[str, str]]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class GoogleSpeechToText:
    def __init__(self) -> None:
        from google.cloud import speech

        self.speech = speech
        self.client = speech.SpeechClient()

    def __call__(self, pcm: bytes, rate: int, language: str) -> str:
        config = self.speech.RecognitionConfig(
            encoding=self.speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=rate,
            language_code=LANGUAGE_CODES[language],
        )
        response = self.client.recognize(config=config, audio=self.speech.RecognitionAudio(content=pcm), timeout=15)
        return " ".join(result.alternatives[0].transcript for result in response.results if result.alternatives).strip()


class GoogleTextToSpeech:
    def __init__(self) -> None:
        from google.cloud import texttospeech

        self.tts = texttospeech
        self.client = texttospeech.TextToSpeechClient()

    def __call__(self, text: str, rate: int, language: str) -> bytes:
        response = self.client.synthesize_speech(
            input=self.tts.SynthesisInput(text=text),
            voice=self.tts.VoiceSelectionParams(
                language_code=LANGUAGE_CODES[language], ssml_gender=self.tts.SsmlVoiceGender.FEMALE),
            audio_config=self.tts.AudioConfig(
                audio_encoding=self.tts.AudioEncoding.LINEAR16, sample_rate_hertz=rate),
            timeout=15,
        )
        # LINEAR16 comes back as a WAV file; the phone needs only the samples.
        with wave.open(io.BytesIO(response.audio_content), "rb") as handle:
            return handle.readframes(handle.getnframes())


class ReplyAudio:
    """Spoken versions of the fixed replies, cached on disk."""

    def __init__(self, synthesise, replies: dict[str, dict[str, str]] | None = None, cache_dir: Path = CACHE_DIR) -> None:
        self.synthesise = synthesise
        self.replies = replies or load_replies()
        self.cache_dir = cache_dir

    def __call__(self, language: str, key: str, rate: int) -> bytes:
        text = self.replies[language][key]
        digest = hashlib.sha256(f"{language}|{rate}|{text}".encode("utf-8")).hexdigest()[:20]
        path = self.cache_dir / f"{digest}.pcm"
        if path.exists():
            return path.read_bytes()
        pcm = self.synthesise(text, rate, language)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(pcm)
        temporary.replace(path)
        return pcm

    def prepare(self, rate: int = 8000) -> None:
        """Create every reply before the first call, so calls do not wait for synthesis."""
        for language, texts in self.replies.items():
            for key in texts:
                self(language, key, rate)
