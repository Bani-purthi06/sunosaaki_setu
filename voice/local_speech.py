"""Speech on the laptop for the web demo: no Google account, no audio leaves the computer.

Speech-to-text: Whisper (large-v3-turbo if downloaded, else small). Text-to-speech: Meta MMS voices (CC-BY-NC 4.0,
non-commercial use only). Download the models once before using this (see docs/PIPELINE.md).
The phone assistant uses voice/speech.py (Google Cloud) instead.
"""
from __future__ import annotations

import io
import os
import zlib
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

STT_MODELS = ("openai/whisper-large-v3-turbo", "openai/whisper-small")  # best first; first downloaded one is used
TTS_MODELS = {"hi": "facebook/mms-tts-hin", "mr": "facebook/mms-tts-mar", "en": "facebook/mms-tts-eng"}
RATE = 16000
MAX_SECONDS = 30
# The MMS voices cannot read digits and would silently skip them, so numbers are spelled out.
SPOKEN_NUMBERS = {
    "hi": {"108": "एक शून्य आठ"},
    "mr": {"108": "एक शून्य आठ", "ॉ": "ा"},  # this voice also has no "ॉ" (as in डॉक्टर)
    "en": {"108": "one zero eight", "1-2": "one to two"},
}


def read_audio(data: bytes) -> np.ndarray:
    """WAV bytes -> mono float audio at 16 kHz."""
    rate, samples = wavfile.read(io.BytesIO(data))
    if samples.dtype == np.uint8:
        audio = (samples.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(samples.dtype, np.integer):
        audio = samples.astype(np.float32) / float(np.iinfo(samples.dtype).max)
    else:
        audio = samples.astype(np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != RATE and len(audio):
        common = gcd(rate, RATE)
        audio = resample_poly(audio, RATE // common, rate // common).astype(np.float32)
    return audio[:RATE * MAX_SECONDS]


def is_silent(audio: np.ndarray, threshold: float = 0.005) -> bool:
    """Whisper invents sentences from silence, so silent recordings must be rejected."""
    if len(audio) < RATE // 2:
        return True
    window = RATE // 10
    loudest = max(float(np.sqrt(np.mean(audio[i:i + window] ** 2))) for i in range(0, len(audio) - window + 1, window))
    return loudest < threshold


def is_garbled(text: str) -> bool:
    """Whisper can loop on one syllable; such text compresses unusually well."""
    raw = text.encode("utf-8")
    return len(raw) > 60 and len(raw) / len(zlib.compress(raw)) > 3.0


class LocalSpeechToText:
    def __init__(self, model_name: str | None = None) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        chosen = model_name or os.getenv("VOICE_STT_MODEL")
        candidates = (chosen,) if chosen else STT_MODELS
        for name in candidates:
            try:
                self.processor = WhisperProcessor.from_pretrained(name, local_files_only=True)
                self.model = WhisperForConditionalGeneration.from_pretrained(
                    name, local_files_only=True, torch_dtype=self.dtype).to(self.device).eval()
                self.name = name
                return
            except (OSError, AttributeError):  # missing, or only partly downloaded
                if name == candidates[-1]:
                    raise

    def __call__(self, audio: np.ndarray, language: str) -> str:
        features = self.processor(audio, sampling_rate=RATE, return_tensors="pt").input_features
        features = features.to(self.device, dtype=self.dtype)
        with self.torch.no_grad():
            tokens = self.model.generate(features, language=language, task="transcribe", max_new_tokens=200)
        text = self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        return "" if is_garbled(text) else text  # empty means "please speak again"


def spoken_form(text: str, language: str) -> str:
    for digits, words in SPOKEN_NUMBERS[language].items():
        text = text.replace(digits, words)
    return text


class LocalTextToSpeech:
    def __init__(self, language: str) -> None:
        from transformers import AutoTokenizer, VitsModel

        self.language = language
        self.tokenizer = AutoTokenizer.from_pretrained(TTS_MODELS[language], local_files_only=True)
        self.model = VitsModel.from_pretrained(TTS_MODELS[language], local_files_only=True).eval()

    def __call__(self, text: str) -> tuple[np.ndarray, int]:
        import torch

        encoded = self.tokenizer(spoken_form(text, self.language), return_tensors="pt")
        torch.manual_seed(0)  # the same sentence always sounds the same
        with torch.no_grad():
            waveform = self.model(**encoded).waveform[0].numpy()
        return waveform, int(self.model.config.sampling_rate)
