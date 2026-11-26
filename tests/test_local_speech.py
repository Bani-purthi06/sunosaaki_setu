import io

import numpy as np
import pandas as pd
from scipy.io import wavfile

from voice.local_speech import RATE, SPOKEN_NUMBERS, is_garbled, is_silent, read_audio, spoken_form
from voice.speech import load_replies


def wav_bytes(samples, rate):
    buffer = io.BytesIO()
    wavfile.write(buffer, rate, samples)
    return buffer.getvalue()


def test_browser_audio_becomes_mono_16k():
    stereo = np.full((48000, 2), 8000, dtype=np.int16)
    audio = read_audio(wav_bytes(stereo, 48000))
    assert audio.ndim == 1 and len(audio) == RATE and audio.dtype == np.float32
    assert 0.2 < float(np.median(audio)) < 0.3


def test_silence_and_clicks_are_rejected():
    assert is_silent(np.zeros(RATE * 2, dtype=np.float32))
    assert is_silent(np.ones(RATE // 10, dtype=np.float32))
    assert not is_silent(np.full(RATE, 0.1, dtype=np.float32))


def test_looping_transcripts_are_rejected():
    assert is_garbled("तो तो " + "द्वा" * 60)
    assert not is_garbled("दो दिन से पेशाब करते समय जलन हो रही है और कमर के निचले हिस्से में दर्द भी है")


def test_emergency_number_is_never_dropped_from_speech():
    for language in ("hi", "mr"):
        for text in load_replies()[language].values():
            spoken = spoken_form(text, language)
            assert "108" not in spoken
            if "108" in text:
                assert SPOKEN_NUMBERS[language]["108"] in spoken


def test_app_offers_at_least_50_sample_questions():
    samples = pd.read_csv("app/sample_questions.csv", encoding="utf-8")
    assert len(samples) >= 50 and samples.text.is_unique
