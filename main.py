"""Women's health query triage: main file (data -> BiLSTM + MuRIL -> results).

Base training code: https://github.com/HxTag/hinglish-sentiment (keep this file in that repo folder).

    python main.py            # GPU (Colab): train if needed, then print all results
    python main.py --show     # only print saved results, no training (use this on the laptop)
    python main.py --retrain  # train again
"""
import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

LABELS = ["general_guidance", "prompt_assessment", "emergency"]
SPLITS = ["train", "validation", "test"]
BILSTM = "bilstm"
MURIL = "google/muril-base-cased"
OTHER_TRANSFORMERS = ["bert-base-multilingual-cased", "xlm-roberta-base"]


def safe_name(name):
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name)


def configure():
    """Switch the repo's config from sentiment to our three urgency classes."""
    path = ROOT / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["label_mapping"] = {label: label for label in LABELS}
    config["label_order"] = LABELS
    config["preprocessing"]["lowercase"] = False  # MuRIL is case-sensitive
    config["bilstm"].update(batch_size=32, epochs=30, patience=5)
    # 10 epochs left MuRIL underfitted on this small dataset (training loss still near its start).
    config["transformer"].update(model_names=[MURIL, *OTHER_TRANSFORMERS], epochs=30, patience=5)
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    Path(config["paths"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    return config


def prepare_data(csv_path, config):
    """Clean the text and split by scenario, so translations never cross train/test."""
    from src.preprocessing import clean_text

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing = {"text", "label", "lang", "group"} - set(df.columns)
    if missing:
        raise SystemExit(f"{csv_path} is missing columns: {sorted(missing)}")
    if df[["text", "label", "lang", "group"]].isna().any().any():
        raise SystemExit("Some cells are empty in the dataset.")
    unknown = sorted(set(df.label) - set(LABELS))
    if unknown:
        raise SystemExit(f"Unknown labels: {unknown}. Allowed: {LABELS}")
    mixed = df.groupby("group").label.nunique()
    if (mixed > 1).any():
        raise SystemExit(f"These groups have more than one label: {list(mixed[mixed > 1].index)}")
    if df.groupby("label").group.nunique().reindex(LABELS, fill_value=0).min() < 7:
        raise SystemExit("Need at least 7 different groups (scenarios) in every class.")
    df["text"] = df.text.map(lambda t: clean_text(t, config["preprocessing"]))
    if df.text.duplicated().any():
        raise SystemExit(f"Repeated sentences: {df.text[df.text.duplicated()].tolist()[:5]}")

    folds = list(StratifiedGroupKFold(7, shuffle=True, random_state=config["seed"]).split(df, df.label, df.group))
    test_ids, val_ids = folds[0][1], folds[1][1]
    parts = {
        "train": df.drop(df.index[list(test_ids) + list(val_ids)]),
        "validation": df.iloc[val_ids],
        "test": df.iloc[test_ids],
    }
    out = Path(config["paths"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_csv(out / f"{name}.csv", index=False)


def fingerprint(name, config):
    """Changes whenever the data or the model settings change."""
    digest = hashlib.sha256()
    for split in SPLITS:
        digest.update((Path(config["paths"]["processed_dir"]) / f"{split}.csv").read_bytes())
    section = "bilstm" if name == BILSTM else "transformer"
    settings = {k: v for k, v in config[section].items() if k != "model_names"}
    digest.update(json.dumps(settings, sort_keys=True).encode())
    return digest.hexdigest()


def use_contiguous_weights():
    """MuRIL weights can fail to save ('non contiguous tensor'); pack them right after loading."""
    from transformers import AutoModelForSequenceClassification as Auto

    if getattr(Auto, "_packs_weights", False):
        return
    original = Auto.from_pretrained.__func__

    def load(cls, *args, **kwargs):
        model = original(cls, *args, **kwargs)
        for parameter in model.parameters():
            parameter.data = parameter.data.contiguous()
        return model

    Auto.from_pretrained = classmethod(load)
    Auto._packs_weights = True


def save_curves(name, results_dir):
    """Plot transformer learning curves from the saved per-epoch history."""
    history = results_dir / f"history_{safe_name(name)}.csv"
    if not history.exists():
        print("No training history found, so no learning curve for", name)
        return
    log = pd.read_csv(history)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for column, label in [("loss", "train"), ("eval_loss", "validation")]:
        if column in log:
            rows = log.dropna(subset=[column])
            axes[0].plot(rows.epoch, rows[column], marker="o", label=label)
    axes[0].set(title=f"{name}: loss", xlabel="Epoch")
    axes[0].legend()
    if "eval_macro_f1" in log:
        rows = log.dropna(subset=["eval_macro_f1"])
        axes[1].plot(rows.epoch, rows.eval_macro_f1, marker="o")
    axes[1].set(title=f"{name}: validation macro-F1", xlabel="Epoch", ylim=(0, 1))
    figure.tight_layout()
    figure.savefig(results_dir / f"curves_{safe_name(name)}.png", dpi=160)
    plt.close(figure)


def train_model(name, config, retrain=False):
    models_dir, results_dir = Path(config["paths"]["models_dir"]), Path(config["paths"]["results_dir"])
    model_dir = models_dir / f"transformer_{safe_name(name)}"
    saved = models_dir / "bilstm_best.pt" if name == BILSTM else model_dir / "config.json"
    stamp = results_dir / f"stamp_{safe_name(name)}.txt"
    key = fingerprint(name, config)
    if not retrain and saved.exists() and stamp.exists() and stamp.read_text() == key:
        print(f"\n[{name}] already trained on this data, skipping.")
        return
    print(f"\n========== Training {name} ==========")
    stamp.unlink(missing_ok=True)
    if name == BILSTM:
        from src.bilstm import run_training

        run_training(config)
    else:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("Transformer training needs a GPU. In Colab: Runtime > Change runtime type > T4 GPU.")
        shutil.rmtree(model_dir, ignore_errors=True)  # remove checkpoints of an older run
        use_contiguous_weights()
        from src.transformer_finetune import run_one

        run_one(name, config, False)
        save_curves(name, results_dir)
        for checkpoint in model_dir.glob("checkpoint-*"):  # several GB each; the best model is already saved
            shutil.rmtree(checkpoint, ignore_errors=True)
        torch.cuda.empty_cache()
    stamp.write_text(key)


def emergency_recall_from(report):
    for line in report.splitlines():
        parts = line.split()
        if parts and parts[0] == "emergency":
            support = int(parts[4])  # recover the exact value from the 2-decimal report
            return round(float(parts[2]) * support) / support if support else float("nan")
    return float("nan")


def show_results(config):
    processed, results = Path(config["paths"]["processed_dir"]), Path(config["paths"]["results_dir"])
    if not all((processed / f"{s}.csv").exists() for s in SPLITS):
        raise SystemExit("No prepared data found. Run training first, or copy data/processed from Colab.")
    data = pd.concat([pd.read_csv(processed / f"{s}.csv").assign(split=s) for s in SPLITS], ignore_index=True)

    print("\n========== DATASET ==========")
    print(f"{len(data)} sentences, {data.group.nunique()} scenarios")
    by_class = pd.crosstab(data.split, data.label).reindex(index=SPLITS, columns=LABELS)
    print(by_class.to_string())
    print("\nLanguage-wise:")
    print(pd.crosstab(data.split, data.lang).reindex(SPLITS).to_string())
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    by_class.plot.bar(ax=axes[0], rot=0, title="Sentences per class in each split")
    data.lang.value_counts().plot.pie(ax=axes[1], autopct="%.0f%%", title="Languages", ylabel="")
    figure.tight_layout()
    figure.savefig(results / "dataset.png", dpi=160)
    plt.close(figure)

    summary = []
    for name in (BILSTM, MURIL):
        prefix = "bilstm" if name == BILSTM else f"transformer_{safe_name(name)}"
        metrics_path = results / f"{prefix}_metrics.json"
        if not metrics_path.exists():
            print(f"\n[{name}] no saved results yet.")
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        report = (results / f"{prefix}_classification_report.txt").read_text(encoding="utf-8")
        print(f"\n========== {name} : test set ==========")
        print(report)
        matrix_path = results / f"{prefix}_confusion_matrix.csv"
        if matrix_path.exists():
            matrix = pd.read_csv(matrix_path, index_col=0)
            print("Confusion matrix (rows = true, columns = predicted):")
            print(matrix.to_string())
            figure, axis = plt.subplots(figsize=(6, 5))
            axis.imshow(matrix.values, cmap="Blues")
            short = ["general", "prompt", "emergency"]
            axis.set(xticks=range(3), yticks=range(3), xticklabels=short, yticklabels=short,
                     xlabel="Predicted", ylabel="True", title=f"{name} confusion matrix")
            top = matrix.values.max()
            for i in range(3):
                for j in range(3):
                    value = matrix.values[i, j]
                    axis.text(j, i, value, ha="center", va="center", color="white" if value > top / 2 else "black")
            figure.tight_layout()
            figure.savefig(results / f"{prefix}_confusion_matrix.png", dpi=160)
            plt.close(figure)
        summary.append({"model": name, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                        "emergency_recall": emergency_recall_from(report),
                        "train_seconds": metrics["training_seconds"]})

    if summary:
        table = pd.DataFrame(summary)
        table.to_csv(results / "main_summary.csv", index=False)
        print("\n========== SUMMARY ==========")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nFigures saved in results/:", ", ".join(sorted(p.name for p in results.glob("*.png"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="symptoms.csv")
    parser.add_argument("--show", action="store_true", help="print saved results without training")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = configure()
    if not args.show:
        prepare_data(args.data, config)
        for name in (BILSTM, MURIL):
            train_model(name, config, args.retrain)
    show_results(config)


if __name__ == "__main__":
    main()
