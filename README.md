# Suno Sakhi (sunosaaki_setu)

A women's health query triage assistant for Indian languages. A woman asks a menstrual, sexual
or pregnancy health question; the system decides how urgent it is (general guidance, see a
doctor soon, or emergency) and answers with a fixed next step. It does not diagnose.

**Academic prototype. Not medical advice. Not for real patients.**

| Part | Status |
|---|---|
| Urgency classifier (BiLSTM, mBERT, XLM-R, MuRIL) | trained and compared on a small dataset |
| UCS551 end-to-end coursework experiments | runner covers traditional ML, NumPy DNN, optimizers, tuning and regularization on `symptoms.csv` |
| Web demo (typed, bulk and voice questions) | typed and bulk working; voice runs on local models |
| Phone assistant (Exotel, Google speech, WebSocket) | code and automated tests only; not yet run with real Google Cloud or Exotel accounts |
| Medical review of labels and spoken replies | pending |

## Quick start (Windows, Python 3.12, NVIDIA GPU)

```powershell
py -3.12 -m venv $HOME\venvs\sunosaaki
& $HOME\venvs\sunosaaki\Scripts\Activate.ps1
pip install -r requirements.txt

python main.py          # train BiLSTM and MuRIL
python benchmark.py     # compare all four models
python run_ucs551_experiments.py  # run coursework comparisons on Suno Sakhi scenarios
streamlit run app/streamlit_app.py
python -m pytest -q
```

Suno Sakhi coursework methodology and output files: [docs/UCS551_SUNO_SAKHI_REPORT.md](docs/UCS551_SUNO_SAKHI_REPORT.md).
Application details, existing model results, phone setup and limitations: [docs/PIPELINE.md](docs/PIPELINE.md).

## Credits

Base training code from <https://github.com/HxTag/hinglish-sentiment>. Pretrained models: MuRIL
and mBERT (Google), XLM-RoBERTa (Meta AI). Prepared with AI assistance.
