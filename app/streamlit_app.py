"""Suno Sakhi web demo: why the project exists, voice, typed and bulk questions, results.

    streamlit run app/streamlit_app.py
"""
import hashlib
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import available_models, load_predictor, predict_text
from src.triage import Decision, apply_safety_rules, load_tau
from voice.speech import load_replies

CONFIG = "config.yaml"
MURIL = "google/muril-base-cased"
NAMES = {MURIL: "MuRIL (proposed)", "bilstm": "BiLSTM", "bert-base-multilingual-cased": "mBERT",
         "xlm-roberta-base": "XLM-R"}
MAX_BULK = 500
RESULT = {
    "emergency": ("🔴", "Emergency: call 108 now", "आपातकाल: अभी 108 पर फ़ोन करें", st.error),
    "prompt_assessment": ("🟠", "See a doctor within 1-2 days", "एक-दो दिन में डॉक्टर को दिखाएँ", st.warning),
    "general_guidance": ("🟢", "General question: talk to your ASHA worker or health centre",
                         "सामान्य सवाल: आशा दीदी या स्वास्थ्य केंद्र से बात करें", st.success),
}
ENGLISH_REPLY = {
    "general_guidance": "Please talk to your ASHA worker or the nearest health centre about this. If there is "
                        "heavy bleeding, severe pain, high fever or fainting, call 108 immediately.",
    "prompt_assessment": "You should see a doctor within 1-2 days. Visit the nearest health centre or ask your "
                         "ASHA worker for help. If it gets worse, call 108 immediately.",
    "emergency": "This could be serious. Do not wait. Call 108 for an ambulance now, or go to a hospital "
                 "immediately with someone.",
}
REASONS = {
    "safety_threshold": "the emergency score crossed the safety threshold",
    "red_flag": "the sentence contains a danger sign",
    "low_confidence": "the model was not sure that this is only a general question",
}
LANGUAGES = {"हिंदी (Hindi)": "hi", "मराठी (Marathi)": "mr", "English": "en"}

st.set_page_config(page_title="Suno Sakhi", page_icon="🌸", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 2.5rem;}
.hero {background: linear-gradient(120deg, #8E2459, #C75B8C); color: #fff; border-radius: 18px; padding: 28px 32px;}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2.4rem;}
.hero p {color: #fff; margin: 6px 0 0; font-size: 1.1rem;}
.card {background: #fff; border: 1px solid #F0D3E0; border-radius: 14px; padding: 16px 18px; height: 100%;
       color: #2B1B24; margin-bottom: 10px;}
.card b {display: block; font-size: 1.05rem; margin-bottom: 4px;}
.step {text-align: center;}
.step span {font-size: 2rem; display: block;}
button[data-baseweb="tab"] p {font-size: 1.05rem;}
</style>
""", unsafe_allow_html=True)


def cards(items, kind=""):
    for column, (title, body) in zip(st.columns(len(items)), items):
        column.markdown(f'<div class="card {kind}"><b>{title}</b>{body}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the language model...")
def cached_model(name):
    return load_predictor(name, CONFIG)


@st.cache_resource(show_spinner="Loading speech recognition...")
def cached_listener():
    from voice.local_speech import LocalSpeechToText

    return LocalSpeechToText()


@st.cache_resource(show_spinner="Loading the voice...")
def cached_voice(language):
    from voice.local_speech import LocalTextToSpeech

    return LocalTextToSpeech(language)


@st.cache_data(show_spinner="Preparing the spoken reply...")
def spoken(text, language):
    return cached_voice(language)(text)


@st.cache_data
def read_table(path, stamp):  # stamp makes the cache refresh when the file changes
    return pd.read_csv(path, encoding="utf-8-sig")


def table(path):
    return read_table(str(path), path.stat().st_mtime) if path.exists() else None


def classify(text, name, use_rules) -> Decision:
    result = predict_text(text[:2000], cached_model(name), CONFIG)
    if not use_rules:
        return Decision(result.label, result.label, result.probabilities)
    tau = load_tau(CONFIG) if name == MURIL else None
    return apply_safety_rules(text[:2000], result.label, result.probabilities, tau)


def reply_text(label, language):
    return ENGLISH_REPLY[label] if language == "en" else load_replies()[language][label]


def show_decision(decision):
    icon, english, hindi, box = RESULT[decision.label]
    box(f"### {icon} {english}\n{hindi}")
    if decision.reasons:
        st.caption(f"The model first said '{decision.model_label}'. Made more urgent because "
                   + " and ".join(REASONS[reason] for reason in decision.reasons) + ".")
    with st.expander("How sure was the model?"):
        for label, value in decision.probabilities.items():
            st.progress(min(max(value, 0.0), 1.0), text=f"{RESULT[label][0]} {label.replace('_', ' ')}: {value:.0%}")


def play(label, language, autoplay):
    try:
        waveform, rate = spoken(reply_text(label, language), language)
    except Exception as error:  # the text reply is already on screen
        st.info(f"Spoken reply is not available ({type(error).__name__}). Please read the text above.")
        return
    st.audio(waveform, sample_rate=rate, autoplay=autoplay)


# ---------------------------------------------------------------- sidebar
found = available_models(CONFIG)
choices = [name for name in NAMES if name in found]
if not choices:
    st.error("No trained model found in models/. Run: python main.py")
    st.stop()
with st.sidebar:
    st.header("Settings")
    selected = st.selectbox("Model", choices, format_func=NAMES.get, key="model")
    use_rules = st.checkbox("Safety rules", value=True, key="rules",
                            help="Rules that can only make an answer more urgent. Same as the phone assistant.")
    st.error("**Emergency?** Call **108**.")
    st.caption("Academic prototype. Not medical advice.")

st.markdown('<div class="hero"><h1>🌸 सुनो सखी · Suno Sakhi</h1>'
            "<p>Ask a women's health question in your own language, and learn how quickly to get help.</p></div>",
            unsafe_allow_html=True)
st.write("")
why, talk, type_tab, bulk, results_tab, safety = st.tabs(
    ["🌸 Why Suno Sakhi", "🎙️ Talk", "⌨️ Type", "📋 Many questions", "📊 Results", "🛡️ Safety & limits"])

# ---------------------------------------------------------------- why
with why:
    st.subheader("Why we built this")
    cards([
        ("🤐 Hard to ask", "Many women hesitate to talk openly about periods, pregnancy or sexual health."),
        ("📍 Help can be far", "In rural areas a doctor may not be close by, and it is hard to judge "
                              "whether a problem can wait."),
        ("🗣️ Language and reading", "Health information is often written, and often not in the woman's own "
                                    "language. Speaking on a phone call is easier."),
    ])
    st.subheader("What Suno Sakhi does")
    cards([
        ('<span>📞</span>1. She asks', "Speaks or types in Hindi or Marathi. Typing also works in English and Hinglish."),
        ('<span>📝</span>2. Speech to text', "The spoken question is turned into written words."),
        ('<span>🧠</span>3. AI judges urgency', "A deep learning model (MuRIL) picks one of three levels."),
        ('<span>🔊</span>4. She hears back', "A fixed, safe next step is spoken to her."),
    ], "step")
    st.subheader("Three possible answers")
    cards([
        ("🟢 General guidance", "Talk to the ASHA worker or health centre."),
        ("🟠 Prompt assessment", "See a doctor within 1-2 days."),
        ("🔴 Emergency", "Call 108 now."),
    ])
    st.info("Suno Sakhi does **not** diagnose or prescribe. It only helps decide **how urgently** to seek help.")

# ---------------------------------------------------------------- talk
with talk:
    st.subheader("Speak your question · अपना सवाल बोलिए")
    st.caption("A phone-call practice run in the browser. Speech is processed on this computer.")
    st.warning("Voice can mishear, especially in Hindi and Marathi. Check the written text. "
               "For heavy bleeding, fainting or severe pain, call 108 without waiting.")
    language_name = st.radio("Language", list(LANGUAGES), horizontal=True, key="voice_language")
    language = LANGUAGES[language_name]
    left, right = st.columns(2)
    recording = left.audio_input("Press the microphone, speak, then press stop", key="recording")
    uploaded = right.file_uploader("Or upload a recorded WAV file", type=["wav"], key="wav")
    source = recording or uploaded
    if source is not None:
        data = source.getvalue()
        key = f"{language}-{hashlib.sha256(data).hexdigest()}"
        try:
            if st.session_state.get("heard_key") != key:
                from voice.local_speech import is_silent, read_audio

                audio = read_audio(data)
                if is_silent(audio):
                    heard = ""
                else:
                    with st.spinner("Listening..."):
                        heard = cached_listener()(audio, language)
                st.session_state.update(heard_key=key, heard=heard)
        except Exception as error:
            st.error(f"Voice could not be processed ({type(error).__name__}). "
                     "Check that the speech models are downloaded, or use the Type tab.")
        else:
            if not st.session_state.heard:
                st.warning("I could not hear anything clearly. Please speak again. In an emergency call 108.")
            else:
                if st.session_state.get("corrected_for") != key:
                    st.session_state.update(corrected_for=key, corrected=st.session_state.heard)
                text = st.text_area("We heard this. Correct it if it is wrong, then press Ctrl+Enter.",
                                    key="corrected")
                if text.strip():
                    try:
                        decision = classify(text, selected, use_rules)
                    except ValueError as error:
                        st.warning(str(error))
                    else:
                        show_decision(decision)
                        st.write(reply_text(decision.label, language))
                        play(decision.label, language, autoplay=True)

# ---------------------------------------------------------------- type
with type_tab:
    st.subheader("Type a question · सवाल लिखिए")
    samples = table(ROOT / "app" / "sample_questions.csv")

    def use_sample():
        if st.session_state.sample:
            st.session_state.query = st.session_state.sample.split(" · ", 1)[1]

    options = [f"{row.language} · {row.text}" for row in samples.itertuples()]
    st.selectbox(f"Pick one of {len(options)} sample questions (or write your own below)", options,
                 index=None, key="sample", on_change=use_sample, placeholder="Choose or search a sample...")
    text = st.text_area("Your question", key="query", height=100, placeholder="अपनी परेशानी लिखिए...")
    if text.strip():
        try:
            decision = classify(text, selected, use_rules)
        except ValueError as error:
            st.warning(str(error))
        else:
            show_decision(decision)
            reply_language = LANGUAGES[st.radio("Reply language", list(LANGUAGES), horizontal=True,
                                                key="reply_language")]
            st.write(reply_text(decision.label, reply_language))
            if st.button("🔊 Listen to the reply", key="listen"):
                play(decision.label, reply_language, autoplay=True)

# ---------------------------------------------------------------- many
with bulk:
    st.subheader(f"Check many questions at once (up to {MAX_BULK})")
    test_set = table(ROOT / "data" / "processed" / "test.csv")

    def load_samples():
        st.session_state.many = "\n".join(table(ROOT / "app" / "sample_questions.csv").text)

    def load_test():
        st.session_state.many = "\n".join(table(ROOT / "data" / "processed" / "test.csv").text)

    one, two = st.columns(2)
    one.button(f"Load {len(options)} sample questions", on_click=load_samples, key="load_samples")
    if test_set is not None:
        two.button(f"Load {len(test_set)} unseen test questions (with correct answers)", on_click=load_test,
                   key="load_test")
    many = st.text_area("One question per line", key="many", height=220)
    csv_file = st.file_uploader("Or upload a CSV file that has a column named text", type=["csv"], key="csv")
    if st.button("Check all questions", type="primary", key="check_all"):
        questions = []
        if csv_file is not None:
            try:
                frame = pd.read_csv(csv_file, encoding="utf-8-sig")
                questions = frame["text"].dropna().astype(str).tolist()
            except Exception:
                st.error("Could not read the file. It must be a UTF-8 CSV with a column named text.")
        else:
            questions = many.splitlines()
        questions = [q.strip() for q in questions if q.strip()]
        if len(questions) > MAX_BULK:
            st.warning(f"Only the first {MAX_BULK} of {len(questions)} questions are checked.")
            questions = questions[:MAX_BULK]
        if not questions:
            st.session_state.pop("table", None)
            st.warning("Add some questions first.")
        else:
            truth = {} if test_set is None else dict(zip(test_set.text, test_set.label))
            bar, rows = st.progress(0.0, text="Checking..."), []
            for number, question in enumerate(questions, 1):
                try:
                    decision = classify(question, selected, use_rules)
                    row = {"question": question, "result": decision.label,
                           "emergency score": round(decision.probabilities["emergency"], 2),
                           "made more urgent by": ", ".join(decision.reasons)}
                except ValueError:
                    row = {"question": question, "result": "could not read"}
                if question in truth:
                    row["correct answer"] = truth[question]
                    row["match"] = "✅" if row["result"] == truth[question] else "❌"
                rows.append(row)
                bar.progress(number / len(questions), text=f"Checked {number} of {len(questions)}")
            bar.empty()
            st.session_state.table = pd.DataFrame(rows)
    if "table" in st.session_state:
        output = st.session_state.table
        counts = output.result.value_counts()
        for column, label in zip(st.columns(4), ["emergency", "prompt_assessment", "general_guidance"]):
            column.metric(f"{RESULT[label][0]} {label.replace('_', ' ')}", int(counts.get(label, 0)))
        st.columns(4)[0].metric("Questions checked", len(output))
        if "match" in output:
            known = output.dropna(subset=["match"])
            right_count = int((known.match == "✅").sum())
            st.info(f"Correct on test questions: {right_count} of {len(known)} ({right_count / len(known):.0%}), "
                    f"using {NAMES[selected]}{' with safety rules' if use_rules else ''}.")
            if use_rules:
                st.caption("The danger-word list was written after seeing the data, so this score is too optimistic. "
                           "Report the numbers in the Results tab.")
        st.dataframe(output, use_container_width=True, hide_index=True)
        # Stop spreadsheet programs from running a question that starts like a formula.
        safe = output.map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v)
        st.download_button("Download results (CSV)", safe.to_csv(index=False).encode("utf-8-sig"),
                           "suno_sakhi_results.csv", "text/csv")

# ---------------------------------------------------------------- results
with results_tab:
    st.subheader("How well do the models do?")
    results = ROOT / "results"
    benchmark = table(results / "benchmark.csv")
    if benchmark is None:
        st.info("Run python benchmark.py to create the comparison.")
    else:
        shown = benchmark.set_index("model")[["accuracy", "macro_f1", "emergency_recall", "under_triage",
                                              "over_triage"]]
        st.dataframe(shown.map(lambda v: f"{v:.1%}"), use_container_width=True)
        st.caption("Emergency recall: share of real emergencies caught. Under-triage: answered less urgent "
                   "than the truth. The test set is small (13 situations), so treat differences as preliminary.")
        if (results / "benchmark.png").exists():
            st.image(str(results / "benchmark.png"))
    graphs = {path.stem.replace("_", " "): path for path in sorted(results.glob("*.png"))
              if path.name != "benchmark.png"}
    if graphs:
        st.subheader("Training graphs and confusion matrices")
        st.image(str(graphs[st.selectbox("Graph", list(graphs), key="graph")]))

# ---------------------------------------------------------------- safety
with safety:
    st.subheader("Safety rules")
    st.markdown("""
- The assistant speaks only **fixed replies**. It never invents medical text.
- Rules can only make an answer **more urgent**: danger-sign words, a safety threshold for MuRIL,
  and "see a doctor" when the model is unsure about a general question.
- If speech is not understood, it asks again.
""")
    st.subheader("Limits")
    st.markdown("""
- Trained on very little data; it **makes mistakes**, including missing some emergencies.
- Labels and replies are **not yet reviewed by a doctor**.
- Speech recognition can mishear, and accuracy on spoken questions has **not been measured**.
- The phone-call version (Exotel and Google Cloud) is written but **not yet tested on real calls**.
- Not tested with rural users. **Not for real patients.**
""")
    st.subheader("Privacy")
    st.write("This app does not save your questions or recordings. Speech is processed on this computer.")
