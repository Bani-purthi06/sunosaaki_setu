"""One urgency decision shared by the web demo and the phone assistant.

The model's answer can only be raised to a more urgent class here, never lowered.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data_loader import load_config
from src.predict import available_models, load_predictor, predict_text

GENERAL, PROMPT, EMERGENCY = "general_guidance", "prompt_assessment", "emergency"
MURIL = "google/muril-base-cased"
BILSTM = "bilstm"
# Chosen on validation data: MuRIL gives correct general answers only about 53% probability.
# Re-check after every retraining.
MIN_GENERAL_CONFIDENCE = 0.50

# Danger signs that always count as an emergency, even if the model disagrees.
# Over-triage (for example on "she is not unconscious") is accepted on purpose.
# These phrases are a safety net, not a medical protocol: a doctor must review them.
_LATIN_FLAGS = [
    r"unconscious", r"fainted", r"passed out", r"not breathing", r"(?:cannot|can't|can not|unable to) breathe",
    r"seizures?", r"convulsions?", r"having fits", r"heavy bleeding", r"bleeding (?:very )?heavily",
    r"vomiting blood", r"snake (?:has )?bit(?:e|ten)?", r"baby (?:is not|isn't|has not|hasn't) mov(?:ing|ed)",
    r"behosh\w*", r"saans nahi", r"daur[ea] pad", r"saanp ne", r"khoon ki ulti", r"bahut (?:zyada|jyada) (?:khoon|bleeding)",
]
_DEVANAGARI_FLAGS = [
    "बेहोश", "बेशुद्ध", "सांस नहीं", "श्वास घेता येत नाही", "श्वास घेत नाही", "दौरे पड़", "झटके येत",
    "बहुत ज्यादा खून", "खूप रक्तस्राव", "खूप रक्त", "खून की उल्टी", "रक्ताची उलटी", "सांप ने काट", "साप चाव",
    "बच्चा नहीं हिल", "बच्चा बिल्कुल नहीं हिल", "बाळ हालचाल करत नाही", "बाळ अजिबात हालचाल",
]


def _normalise(text: str) -> str:
    """Make common spelling variants (speech-to-text output) compare equal."""
    value = unicodedata.normalize("NFD", text.lower())
    value = value.replace("़", "").replace("ँ", "ं").replace("’", "'")  # nukta, chandrabindu
    return " ".join(unicodedata.normalize("NFC", value).split())


_LATIN_PATTERN = re.compile(r"(?<![a-z])(?:" + "|".join(_LATIN_FLAGS) + r")(?![a-z])")
_DEVANAGARI_NORMALISED = [_normalise(flag) for flag in _DEVANAGARI_FLAGS]


def has_red_flag(text: str) -> bool:
    value = _normalise(text)
    return bool(_LATIN_PATTERN.search(value)) or any(flag in value for flag in _DEVANAGARI_NORMALISED)


@dataclass(frozen=True)
class Decision:
    label: str
    model_label: str
    probabilities: dict[str, float]
    reasons: tuple[str, ...] = ()


def apply_safety_rules(text: str, model_label: str, probabilities: dict[str, float], tau: float | None) -> Decision:
    label, reasons = model_label, []
    if label != EMERGENCY and tau is not None and probabilities[EMERGENCY] >= tau:
        label = EMERGENCY
        reasons.append("safety_threshold")
    if label != EMERGENCY and has_red_flag(text):
        label = EMERGENCY
        reasons.append("red_flag")
    if label == GENERAL and probabilities[GENERAL] < MIN_GENERAL_CONFIDENCE:
        label = PROMPT
        reasons.append("low_confidence")
    return Decision(label, model_label, probabilities, tuple(reasons))


def load_tau(config_path: str | Path = "config.yaml") -> float | None:
    """Threshold chosen on validation data by benchmark.py, if it has been run."""
    path = Path(load_config(config_path)["paths"]["results_dir"]) / "safety_threshold.json"
    return json.loads(path.read_text(encoding="utf-8"))["tau"] if path.exists() else None


class Triage:
    """Load the model once, then classify one sentence at a time."""

    def __init__(self, config_path: str | Path = "config.yaml", model_name: str | None = None) -> None:
        found = available_models(config_path)
        if model_name is None:
            model_name = next((name for name in (MURIL, BILSTM) if name in found), None)
        if model_name not in found:
            raise FileNotFoundError("No trained model found in models/. Run: python main.py")
        self.config_path = config_path
        self.model_name = model_name
        self.predictor: dict[str, Any] = load_predictor(model_name, config_path)
        # The threshold was tuned for MuRIL only.
        self.tau = load_tau(config_path) if model_name == MURIL else None

    def __call__(self, text: str) -> Decision:
        result = predict_text(text[:2000], self.predictor, self.config_path)
        return apply_safety_rules(text[:2000], result.label, result.probabilities, self.tau)
