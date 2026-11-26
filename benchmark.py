"""Comparative benchmark: BiLSTM, mBERT, XLM-R and MuRIL on the same test set.

    python benchmark.py          # GPU (Colab): train any missing model, then compare
    python benchmark.py --show   # only print the saved comparison

The last row adds a safety threshold to MuRIL: predict "emergency" whenever its
probability is at least tau. tau is chosen on the validation set only.
"""
import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from main import BILSTM, LABELS, MURIL, OTHER_TRANSFORMERS, configure, prepare_data, train_model

MODELS = {BILSTM: "BiLSTM", OTHER_TRANSFORMERS[0]: "mBERT", OTHER_TRANSFORMERS[1]: "XLM-R", MURIL: "MuRIL"}
EMERGENCY = LABELS.index("emergency")


def apply_threshold(probs, tau):
    predicted = probs.argmax(1)
    if tau is not None:
        predicted[probs[:, EMERGENCY] >= tau] = EMERGENCY
    return predicted


def scores(actual, predicted):
    emergencies = actual == EMERGENCY
    return {
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, labels=[0, 1, 2], average="macro", zero_division=0),
        "emergency_recall": float((predicted[emergencies] == EMERGENCY).mean()),
        "under_triage": float((predicted < actual).mean()),
        "over_triage": float((predicted > actual).mean()),
    }


def choose_tau(probs, actual):
    """Raise emergency recall on validation while losing at most 0.02 macro-F1."""
    base = scores(actual, apply_threshold(probs, None))
    best = None
    for tau in np.round(np.arange(0.15, 0.501, 0.05), 2):
        result = scores(actual, apply_threshold(probs, tau))
        if result["macro_f1"] >= base["macro_f1"] - 0.02 and result["emergency_recall"] > base["emergency_recall"]:
            candidate = (result["emergency_recall"], float(tau))
            best = candidate if best is None else max(best, candidate)
    return None if best is None else best[1]


def show(results):
    path = results / "benchmark.csv"
    if not path.exists():
        raise SystemExit("No benchmark yet. Run: python benchmark.py")
    table = pd.read_csv(path)
    print("\n========== BENCHMARK (same test set) ==========")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    extra = results / "muril_by_language.csv"
    if extra.exists():
        print("\n========== MuRIL by language ==========")
        print(pd.read_csv(extra).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    tau_path = results / "safety_threshold.json"
    if tau_path.exists():
        tau = json.loads(tau_path.read_text())["tau"]
        if tau is None:
            print("\nSafety threshold: no value improved emergency recall on validation, so it changes nothing.")
        else:
            print(f"\nSafety threshold (chosen on validation): tau = {tau}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="symptoms.csv")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = configure()
    results = Path(config["paths"]["results_dir"])
    if args.show:
        show(results)
        return

    prepare_data(args.data, config)
    for name in MODELS:
        train_model(name, config, args.retrain)

    from src.predict import load_predictor, predict_text

    processed = Path(config["paths"]["processed_dir"])
    validation, test = (pd.read_csv(processed / f"{n}.csv") for n in ("validation", "test"))
    val_y, test_y = (frame.label.map(LABELS.index).to_numpy() for frame in (validation, test))

    rows = []
    for name, title in MODELS.items():
        predictor = load_predictor(name, "config.yaml")

        def probabilities(frame):
            output = [predict_text(text, predictor, "config.yaml").probabilities for text in frame.text]
            return np.array([[item[label] for label in LABELS] for item in output])

        val_probs = probabilities(validation)
        started = time.perf_counter()
        test_probs = probabilities(test)
        ms = 1000 * (time.perf_counter() - started) / len(test)
        predicted = apply_threshold(test_probs, None)
        rows.append({"model": title, **scores(test_y, predicted), "cpu_ms_per_query": ms})

        if name == MURIL:
            tau = choose_tau(val_probs, val_y)
            (results / "safety_threshold.json").write_text(json.dumps({"tau": tau}))
            safe = apply_threshold(test_probs, tau)
            rows.append({"model": "MuRIL + safety threshold", **scores(test_y, safe), "cpu_ms_per_query": ms})
            by_language = [{"lang": lang, "sentences": int((test.lang == lang).sum()),
                            **scores(test_y[(test.lang == lang).to_numpy()], safe[(test.lang == lang).to_numpy()])}
                           for lang in sorted(test.lang.unique())]
            pd.DataFrame(by_language).to_csv(results / "muril_by_language.csv", index=False)
            test.assign(muril=[LABELS[i] for i in predicted], muril_safety=[LABELS[i] for i in safe],
                        p_emergency=test_probs[:, EMERGENCY].round(3)).to_csv(
                results / "test_predictions.csv", index=False)
            pd.DataFrame(confusion_matrix(test_y, safe, labels=[0, 1, 2]), index=LABELS, columns=LABELS).to_csv(
                results / "muril_safety_confusion_matrix.csv")

    table = pd.DataFrame(rows)
    table.to_csv(results / "benchmark.csv", index=False)
    axis = table.set_index("model")[["accuracy", "macro_f1", "emergency_recall"]].plot.bar(figsize=(10, 4.8), rot=15)
    axis.set(ylim=(0, 1.15), xlabel="", title=f"Test set comparison ({len(test)} sentences)")
    axis.legend(ncol=3, loc="upper center")
    plt.tight_layout()
    plt.savefig(results / "benchmark.png", dpi=180)
    plt.close()

    show(results)
    print(f"\nTest set: {len(test)} sentences from {test.group.nunique()} scenarios. "
          "It is small, so treat differences between models as preliminary.")


if __name__ == "__main__":
    main()
