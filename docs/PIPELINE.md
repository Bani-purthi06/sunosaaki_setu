# Suno Sakhi: women's health query triage over phone, in Indian languages

## 1. Project in one line

A woman asks a menstrual, sexual or pregnancy health question in her own language. A deep
learning model decides **how urgent** it is, and the assistant replies with a fixed, safe
next step.

| Class | Meaning | Reply |
|---|---|---|
| `general_guidance` | information or a mild, common concern | talk to the ASHA worker or health centre |
| `prompt_assessment` | needs a doctor soon | see a doctor within 1-2 days |
| `emergency` | danger sign | call 108 now |

It does **not** diagnose, prescribe or answer the medical question itself.

## 2. Two ways to use it

| | Web demo | Phone assistant |
|---|---|---|
| Input | typed, spoken (browser microphone or WAV) or up to 500 questions at once | spoken on a call |
| Languages | typed: English, Hindi, Marathi, Hinglish; voice: Hindi, Marathi, English | Hindi, Marathi |
| Speech | on the laptop: Whisper small and MMS voices | Google Cloud |
| Runs on | laptop | laptop or server, Google Cloud, Exotel |
| Code | `app/streamlit_app.py`, `voice/local_speech.py` | `voice/` |

Both use the same model and the same safety rules (`src/triage.py`).

Web demo tabs: Why Suno Sakhi, Talk, Type (60 sample questions), Many questions (samples,
52 unseen test questions or CSV upload, with CSV download), Results, Safety and limits.

The speech models are downloaded once (about 1.4 GB):

```powershell
python -c "from transformers import AutoTokenizer, VitsModel, WhisperProcessor, WhisperForConditionalGeneration as W; [(AutoTokenizer.from_pretrained('facebook/mms-tts-'+l), VitsModel.from_pretrained('facebook/mms-tts-'+l)) for l in ('hin','mar','eng')]; WhisperProcessor.from_pretrained('openai/whisper-small'); W.from_pretrained('openai/whisper-small')"
```

## 3. Full flow

```
OFFLINE (training)
  symptoms.csv -> clean -> group split -> train BiLSTM, mBERT, XLM-R, MuRIL
               -> pick safety threshold on validation -> evaluate on test -> models/

ONLINE (phone call)
  Caller -> Exotel number -> Voicebot applet -- WebSocket, PCM audio --> voice/server.py
     1. greeting; press 1 for Hindi, 2 for Marathi
     2. detect when the caller stops speaking        voice/audio.py
     3. speech -> text (Google Speech-to-Text)       voice/speech.py
     4. text -> urgency (MuRIL) -> safety rules      src/triage.py
     5. pick the fixed reply for that class          voice/replies.yaml
     6. text -> speech (Google Text-to-Speech, made once and cached)
     7. send audio back to the caller, then listen again
```

No translation step is used: MuRIL reads Hindi and Marathi directly.

## 4. Dataset

File: `symptoms.csv`, columns `text, label, lang, group`.

- 90 scenarios x 4 languages (en, hi, mr, hinglish) = 360 sentences.
- 30 scenarios (120 sentences) in each class.
- `group` is the scenario id. All language versions of one scenario share it.
- **To fill in:** who wrote the sentences and who verified the labels. A doctor should check
  them, especially the emergency class.

## 5. Preparing the data (`main.py`)

1. Check columns, empty cells, unknown labels and repeated sentences.
2. Clean the text with the same function the demo and phone assistant use: remove HTML, links
   and mentions, convert emoji to words, shorten characters repeated more than twice, tidy
   spaces. No lowercasing, because MuRIL is case-sensitive.
3. Split by scenario into 7 folds (stratified): 1 fold test, 1 validation, 5 train. A
   translation of a test sentence can therefore never appear in training.

## 6. Models

| Model | Type | Settings |
|---|---|---|
| BiLSTM | trained from scratch on whitespace words | embedding 64, hidden 64, dropout 0.3, Adam 0.001, batch 32, up to 30 epochs, patience 5 |
| mBERT `bert-base-multilingual-cased` | fine-tuned transformer | AdamW 2e-5, weight decay 0.01, batch 16, up to 30 epochs, patience 5 |
| XLM-R `xlm-roberta-base` | fine-tuned transformer | same |
| **MuRIL** `google/muril-base-cased` (proposed) | fine-tuned transformer, pretrained on Indian languages | same |

All use class-weighted cross-entropy. The best epoch is chosen by validation macro-F1.

## 6A. UCS551 coursework experiments

Run `python run_ucs551_experiments.py` to execute the separate assignment experiment suite
directly on `symptoms.csv`. It uses the same three urgency labels, cleans text with the shared
preprocessor, and keeps all four language versions of a scenario in one split. The outer
train/validation/test split and five-fold model-selection CV are both stratified by scenario
group. Vectorization and feature selection are fitted inside each CV fold to avoid leakage.

The suite compares BoW and TF-IDF; no reduction, Chi-square, Mutual Information and Truncated
SVD; KNN, Decision Tree, Random Forest and Naive Bayes (plus Logistic Regression and Linear
SVM); and the existing NumPy-only scratch DNN. It runs all six scratch optimizers, activation
and initialization comparisons, validation-based random search, L1/L2/dropout/early-stopping
studies, independent test metrics and error analysis. It does not apply the production safety
rules to benchmark predictions.

Generated files are written to `results/ucs551/` and are ignored by Git. The dataset contains
only 90 scenarios, so test estimates are preliminary; this experiment suite is a coursework
comparison, not clinical validation. Dataset authorship, annotation process and clinical
review are not documented yet. See [the UCS551 report](UCS551_SUNO_SAKHI_REPORT.md) for the full
methodology, artifact list and limitations.

## 7. Safety rules (`src/triage.py`)

The rules can only make an answer more urgent, never less.

1. **Safety threshold:** MuRIL only. Answer `emergency` if its probability is at least `tau`.
   `benchmark.py` picks `tau` on validation data (it may pick none).
2. **Danger-sign words:** phrases such as unconscious, cannot breathe, fits, snake bite or
   heavy bleeding always give `emergency`.
3. **Low confidence:** a `general_guidance` answer below 50% becomes `prompt_assessment`.
   The value was chosen on validation data and must be re-checked after retraining.

The word list was written by people who had seen the dataset, so measuring it on this test set
would overstate it. Benchmark scores cover the model and the threshold only.

Failure handling on a call: if nothing is heard, ask again; after three tries or any service
error, play a message that tells the caller to call 108 if the problem is serious.

## 8. Metrics

Accuracy, macro-F1, per-class precision and recall, confusion matrix, plus:

- **Emergency recall:** share of real emergencies that are caught. The most important number.
- **Under-triage:** answered less urgent than the truth (dangerous).
- **Over-triage:** answered more urgent than the truth (costs time, but safer).

## 9. Results

Trained on a laptop GPU (RTX 4050). Re-running may change the numbers slightly.

Split:

| Split | Sentences | Scenarios | general | prompt | emergency |
|---|---|---|---|---|---|
| train | 256 | 64 | 80 | 92 | 84 |
| validation | 52 | 13 | 20 | 12 | 20 |
| test | 52 | 13 | 20 | 16 | 16 |

Comparison on the same test set:

| Model | Accuracy | Macro-F1 | Emergency recall | Under-triage | Over-triage |
|---|---|---|---|---|---|
| BiLSTM | 53.8% | 0.532 | 37.5% (6/16) | 23.1% | 23.1% |
| mBERT | 63.5% | 0.601 | 50.0% (8/16) | 23.1% | 13.5% |
| XLM-R | 67.3% | 0.643 | 62.5% (10/16) | 15.4% | 17.3% |
| MuRIL | 75.0% | 0.711 | 81.2% (13/16) | 15.4% | 9.6% |
| MuRIL + safety threshold (tau = 0.40) | 76.9% | 0.730 | 87.5% (14/16) | 13.5% | 9.6% |

MuRIL per class (model only):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| general_guidance | 0.80 | 1.00 | 0.89 |
| prompt_assessment | 0.67 | 0.38 | 0.48 |
| emergency | 0.72 | 0.81 | 0.76 |

MuRIL + safety threshold per language (13 sentences each):

| Language | Accuracy | Macro-F1 | Emergency recall |
|---|---|---|---|
| English | 76.9% | 0.707 | 100% |
| Hindi | 76.9% | 0.744 | 75% |
| Marathi | 84.6% | 0.822 | 100% |
| Hinglish | 69.2% | 0.636 | 75% |

How to read these results

- MuRIL scored highest in this experiment. With 52 test sentences from 13 scenarios, one
  scenario is about 8% of accuracy, so the gaps between models are preliminary.
- MuRIL gets 100% on training data, 88.5% on validation and 75.0% on test: it learns the
  training scenarios but generalises less well to new topics.
- `prompt_assessment` is the weakest class; it is confused with both neighbours.
- The danger-word list and the low-confidence rule are not included in the table above.
- Transformer training was first set to 10 epochs. After MuRIL's first run (77% test
  accuracy) it was raised to 30 for all transformers, because training loss was still high and
  validation scores were still rising. The test score had been seen when this was decided.

Graphs are in `results/`: `benchmark.png`, `curves_*.png`, confusion matrices, `dataset.png`.

## 10. Project files

```
main.py                data -> BiLSTM + MuRIL -> reports
benchmark.py           four models compared, safety threshold
train_live.py          show training in the terminal without replacing saved models
symptoms.csv           dataset
config.yaml            settings (main.py updates it)
app/streamlit_app.py   web demo
src/                   preprocessing, training, prediction (from the base repo), triage.py
voice/                 phone assistant: server, call logic, audio, speech, replies
tests/                 automated tests
data/processed/        train / validation / test files (generated)
models/, results/      trained models, scores and graphs (generated)
```

## 11. How to run (Windows, NVIDIA GPU)

Keep the virtual environment outside OneDrive.

```powershell
py -3.12 -m venv $HOME\venvs\sunosaaki
& $HOME\venvs\sunosaaki\Scripts\Activate.ps1
pip install -r requirements.txt

python main.py                  # train BiLSTM and MuRIL
python benchmark.py             # train mBERT and XLM-R, compare all four
python main.py --show           # print saved results
python benchmark.py --show
streamlit run app/streamlit_app.py
python train_live.py            # watch BiLSTM train; add --muril for MuRIL
python -m pytest -q
```

## 12. Phone assistant setup

**Step 1: test on the laptop without any account**

```powershell
python -m voice.simulate --text "पेशाब में जलन हो रही है" --lang hi
```

**Step 2: Google Cloud.** Create a project with billing, enable Speech-to-Text and
Text-to-Speech, create a service account key, and keep the key file outside the project
folder. Copy `.env.example` to `.env`, set the key path, a user name and a long random
password (letters and digits, because they go inside a URL).

```powershell
python -m voice.simulate --wav question.wav --lang mr    # real speech in, spoken reply out
```

**Step 3: server.** Run `python -m voice.server` and give it a public `wss://` address
(for a demo, a tunnel tool such as ngrok or Cloudflare Tunnel).

**Step 4: Exotel.** In an Exotel account with a phone number and the Voicebot applet enabled,
build a call flow with the Voicebot applet and set its URL to
`wss://USER:PASSWORD@your-host/exotel`. Add a following applet as a fallback in case the
server closes the connection. Protocol reference:
<https://developer.exotel.com/docs/agentstream/stream-voicebot-applet>

**Step 5: tune on real calls.** `VOICE_SILENCE_THRESHOLD` (raise it if background noise keeps
the assistant waiting, lower it if quiet speakers are missed). Check the sample rate and audio
chunk behaviour, which Exotel's pages do not describe consistently.

## 13. Test cases (fill "Result" after testing)

| ID | Action | Expected | Result |
|---|---|---|---|
| TC-01 | open web demo with trained models | page and model list | |
| TC-02 | pick sample questions in the Type tab | urgency box and reply | |
| TC-03 | type a new question, Ctrl+Enter | result updates | |
| TC-11 | check 52 test questions in Many questions | table, counts, download | |
| TC-12 | record a Hindi question in Talk | transcript, urgency, spoken reply | |
| TC-13 | record silence in Talk | asks to speak again | |
| TC-04 | enter only spaces / only a link | no result / warning | |
| TC-05 | type "she is unconscious" | emergency | |
| TC-06 | call the number | greeting in Hindi and Marathi | |
| TC-07 | press 2 and ask in Marathi | Marathi reply | |
| TC-08 | stay silent or make noise | no false answer, or asks again | |
| TC-09 | disconnect the internet, then ask | error message mentioning 108 | |
| TC-10 | connect with a wrong password | connection refused | |

## 14. Showing it (suggested order)

1. Problem, dataset, models.
2. Web demo: one question per class.
3. `main.py --show` and `benchmark.py --show`.
4. Phone call, or `voice.simulate --wav` if telephony is not ready.
5. Safety rules, limitations, future work.

## 15. Viva questions

- **Why triage and not answering?** A wrong generated answer can harm someone. The system
  only says how urgently to seek help.
- **Why MuRIL?** Pretrained on Indian languages and transliterated text. Say that it scored
  best only if your results show it.
- **How was data leakage avoided?** All language versions of a scenario stay in one split.
- **Why emergency recall?** Missing an emergency is the costliest mistake.
- **What is your contribution?** Adapting a sentiment pipeline to three urgency classes,
  scenario-wise splitting, a four-model comparison, safety rules, the web demo and the phone
  assistant. The base training code and pretrained models are not ours.

## 16. Limitations and future work

Limitations

- Very small dataset; the test set has only about 13 scenarios, so differences between models
  are preliminary.
- Labels and spoken replies are not yet clinically reviewed.
- Trained on typed sentences; accuracy on speech-to-text output from real calls is unmeasured.
- The model always chooses one of three classes, even for unrelated talk.
- A Marathi caller who does not press 2 is transcribed as Hindi.
- The caller cannot interrupt a reply by speaking (only by pressing 1 or 2).
- Not tested with rural users, dialects or noisy lines. Not for real patients.

Future work: more data reviewed by doctors, more languages, verified answers to common
questions, handover to a human health worker, field testing with consent.

## 17. Privacy

The code does not save or log caller audio, words or phone numbers. Audio still passes through
Exotel and Google Cloud; check their recording and retention settings and tell callers.

## 18. Credits

- Base training code: <https://github.com/HxTag/hinglish-sentiment> (no licence file was found;
  ask the author before publishing a copy).
- Pretrained models: MuRIL and mBERT (Google), XLM-RoBERTa (Meta AI).
- Web demo speech: Whisper (OpenAI) and MMS text-to-speech voices (Meta AI, CC-BY-NC 4.0,
  non-commercial use only).
- The 60 sample questions in `app/sample_questions.csv` were written with AI assistance and are
  not used to measure accuracy.
- Code and documents prepared with AI assistance; follow your course rules on declaring it.
