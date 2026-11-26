import pandas as pd
import pytest

from src.triage import EMERGENCY, GENERAL, PROMPT, apply_safety_rules, has_red_flag


def probs(general, prompt, emergency):
    return {GENERAL: general, PROMPT: prompt, EMERGENCY: emergency}


@pytest.mark.parametrize("text", [
    "She is unconscious", "I cannot breathe", "woh behosh hai", "वह बेहोश हो गई", "साँस नहीं ली जा रही",
    "सांस नहीं आ रही", "ती बेशुद्ध आहे", "मला साप चावला आहे", "बहुत ज़्यादा खून आ रहा है",
])
def test_danger_signs_are_detected(text):
    assert has_red_flag(text)


@pytest.mark.parametrize("text", [
    "What are the benefits of folic acid", "माहवारी का हिसाब कैसे रखें", "मला पॅड सापडत नाही",
])
def test_similar_words_are_not_danger_signs(text):
    assert not has_red_flag(text)


def test_no_general_question_in_the_dataset_is_a_red_flag():
    data = pd.read_csv("symptoms.csv", encoding="utf-8-sig")
    flagged = data[(data.label == GENERAL) & data.text.map(has_red_flag)]
    assert flagged.empty, flagged.text.tolist()


def test_red_flag_overrides_a_confident_model():
    decision = apply_safety_rules("वह बेहोश है", GENERAL, probs(0.98, 0.01, 0.01), None)
    assert decision.label == EMERGENCY and decision.reasons == ("red_flag",)


def test_threshold_raises_to_emergency():
    decision = apply_safety_rules("pain", PROMPT, probs(0.1, 0.6, 0.3), 0.25)
    assert decision.label == EMERGENCY and decision.model_label == PROMPT


def test_unsure_general_answer_becomes_see_a_doctor():
    assert apply_safety_rules("pain", GENERAL, probs(0.45, 0.35, 0.2), None).label == PROMPT
    assert apply_safety_rules("pain", GENERAL, probs(0.53, 0.27, 0.2), None).label == GENERAL


def test_rules_never_lower_urgency():
    assert apply_safety_rules("hello", EMERGENCY, probs(0.3, 0.3, 0.4), 0.5).label == EMERGENCY
    assert apply_safety_rules("hello", PROMPT, probs(0.1, 0.8, 0.1), None).label == PROMPT
