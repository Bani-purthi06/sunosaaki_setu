"""Try the assistant on the laptop, without Exotel.

    python -m voice.simulate --text "पेशाब में जलन है" --lang hi     # model only, no Google account needed
    python -m voice.simulate --wav question.wav --lang mr            # Google speech-to-text + spoken reply

The WAV file must be mono, 16-bit (8000 or 16000 Hz).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--wav")
    parser.add_argument("--lang", choices=["hi", "mr"], default="hi")
    parser.add_argument("--out", default="results/reply.wav", help="where to save the spoken reply (with --wav)")
    args = parser.parse_args()
    wav = Path(args.wav).resolve() if args.wav else None
    out = Path(args.out).resolve()
    os.chdir(ROOT)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Windows consoles default to a non-Devanagari code page

    from dotenv import load_dotenv

    from src.triage import Triage
    from voice.speech import load_replies

    load_dotenv(ROOT / ".env")
    triage = Triage()
    if wav:
        from voice.audio import read_wav, write_wav
        from voice.speech import GoogleSpeechToText, GoogleTextToSpeech, ReplyAudio

        pcm, rate = read_wav(wav)
        text = GoogleSpeechToText()(pcm, rate, args.lang)
        if not text:
            raise SystemExit("Speech-to-text heard nothing.")
    else:
        text = args.text
    decision = triage(text)
    print(f"Model      : {triage.model_name}")
    print(f"Heard      : {text}")
    print(f"Model says : {decision.model_label}")
    print("Scores     : " + ", ".join(f"{k} {v:.0%}" for k, v in decision.probabilities.items()))
    print(f"Final      : {decision.label}  (safety rules: {', '.join(decision.reasons) or 'none'})")
    print(f"Reply      : {load_replies()[args.lang][decision.label]}")
    if wav:
        out.parent.mkdir(parents=True, exist_ok=True)
        write_wav(out, ReplyAudio(GoogleTextToSpeech())(args.lang, decision.label, rate), rate)
        print(f"Spoken reply saved to {out}")


if __name__ == "__main__":
    main()
