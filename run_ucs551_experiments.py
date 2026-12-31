"""
End-to-end UCS551 experiment runner for Suno Sakhi (sunosaaki_setu).
Generates all tables, JSON metrics, and mandatory visualizations in results/ucs551/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.ml_pipeline import build_features, evaluate_predictions, train_text_models
from src.preprocessing import clean_text
from src.scratch_dnn import ScratchDNN
from src.scratch_optimizers import build_optimizer

ROOT = Path(__file__).resolve().parent
LABELS = ["general_guidance", "prompt_assessment", "emergency"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
OUT_DIR = ROOT / "results/ucs551"
DATA_PATH = ROOT / "symptoms.csv"


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, validate, and split symptoms by scenario to prevent translation leakage."""
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    required = {"text", "label", "lang", "group"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"{DATA_PATH} is missing columns: {sorted(missing_columns)}")
    if df[list(required)].isna().any().any():
        raise ValueError("Dataset contains missing text, label, language, or scenario group.")

    df = df.copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)
    df["lang"] = df["lang"].astype(str)
    df["group"] = df["group"].astype(str)
    unknown_labels = sorted(set(df["label"]) - set(LABELS))
    if unknown_labels:
        raise ValueError(f"Unknown labels: {unknown_labels}")
    mixed_groups = df.groupby("group")["label"].nunique()
    if (mixed_groups > 1).any():
        raise ValueError("Each scenario group must have exactly one urgency label.")
    df["clean_text"] = df["text"].map(lambda text: clean_text(text, {"lowercase": False}))
    if df["clean_text"].eq("").any():
        raise ValueError("Dataset contains empty text after preprocessing.")
    if df["clean_text"].duplicated().any():
        raise ValueError("Dataset contains duplicate normalized sentences.")

    groups_per_label = df.groupby("label")["group"].nunique().reindex(LABELS, fill_value=0)
    if (groups_per_label < 7).any():
        raise ValueError("Each urgency class needs at least seven independent scenarios.")

    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    folds = list(splitter.split(df, df["label"], df["group"]))
    test_indices, validation_indices = folds[0][1], folds[1][1]
    train_indices = np.setdiff1d(np.arange(len(df)), np.concatenate([test_indices, validation_indices]))
    splits = (
        df.iloc[train_indices].copy(),
        df.iloc[validation_indices].copy(),
        df.iloc[test_indices].copy(),
    )
    group_sets = [set(part["group"]) for part in splits]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Scenario leakage detected between train, validation, and test.")

    for part in splits:
        part["label_id"] = part["label"].map(LABEL_TO_ID).astype(int)
    return splits


def plot_class_distribution(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    combined = pd.concat(
        [
            train_df.assign(split="Train"),
            val_df.assign(split="Validation"),
            test_df.assign(split="Test"),
        ],
        ignore_index=True,
    )
    sns.countplot(data=combined, x="label", hue="split", order=LABELS, ax=axes[0])
    axes[0].set_title("Class Distribution Across Splits")
    axes[0].set_xlabel("Urgency Class")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=15)

    sns.countplot(data=combined, x="lang", hue="label", hue_order=LABELS, ax=axes[1])
    axes[1].set_title("Language vs. Urgency Class Distribution")
    axes[1].set_xlabel("Language")
    axes[1].set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "class_distribution.png", dpi=150)
    plt.close()


def save_dataset_profile(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    combined = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="validation"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )
    profile = {
        "records": int(len(combined)),
        "scenarios": int(combined["group"].nunique()),
        "languages": sorted(combined["lang"].unique().tolist()),
        "class_counts": combined["label"].value_counts().reindex(LABELS, fill_value=0).to_dict(),
        "language_counts": combined["lang"].value_counts().sort_index().to_dict(),
        "split_records": {name: int(len(part)) for name, part in zip(
            ("train", "validation", "test"), (train_df, val_df, test_df)
        )},
        "split_scenarios": {
            name: int(part["group"].nunique())
            for name, part in zip(("train", "validation", "test"), (train_df, val_df, test_df))
        },
        "duplicate_normalized_sentences": int(combined["clean_text"].duplicated().sum()),
        "missing_values": int(combined[["text", "label", "lang", "group"]].isna().sum().sum()),
        "mean_characters": float(combined["clean_text"].str.len().mean()),
    }
    (OUT_DIR / "dataset_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")


def run_feature_and_ml_experiments(train_df, val_df, test_df):
    y_train = train_df["label_id"].to_numpy()
    y_test = test_df["label_id"].to_numpy()
    train_texts = train_df["clean_text"].tolist()
    test_texts = test_df["clean_text"].tolist()
    train_groups = train_df["group"].to_numpy()
    feature_rows = []
    for feature_method in ("bow", "tfidf"):
        for reduction_method in ("none", "chi2", "mutual_info", "svd"):
            feature_rows.extend(
                train_text_models(
                    train_texts,
                    y_train,
                    train_groups,
                    test_texts,
                    y_test,
                    feature_method=feature_method,
                    reduction_method=reduction_method,
                )
            )
    feature_df = pd.DataFrame(feature_rows)
    feature_df.to_csv(OUT_DIR / "feature_and_ml_comparison.csv", index=False)

    # Reference traditional ML comparison for the final model table.
    X_tr, X_va, X_te, _ = build_features(
        train_texts,
        val_df["clean_text"].tolist(),
        test_texts,
        method="tfidf",
        max_features=800,
    )
    ml_results = feature_df[
        (feature_df["features"] == "tfidf") & (feature_df["dim_reduction"] == "none")
    ].to_dict(orient="records")
    pd.DataFrame(ml_results).to_csv(OUT_DIR / "ml_benchmark.csv", index=False)
    return X_tr.toarray(), X_va.toarray(), X_te.toarray(), ml_results


def run_optimizer_comparison(X_tr, y_tr, X_va, y_va, X_te, y_te):
    input_dim = X_tr.shape[1]
    n_classes = len(LABELS)
    base_dnn = ScratchDNN([input_dim, 64, 32, n_classes], activation="relu", init_method="he", seed=42)
    init_weights = base_dnn.get_weights_copy()

    configs = [
        ("Batch GD", "batch", 0.5, len(X_tr)),
        ("SGD", "sgd", 0.01, 1),
        ("Mini-Batch GD", "minibatch", 0.1, 32),
        ("Momentum", "momentum", 0.1, 32),
        ("RMSProp", "rmsprop", 0.005, 32),
        ("Adam", "adam", 0.005, 32),
    ]

    opt_results = []
    histories = {}
    for label, opt_name, lr, bs in configs:
        dnn = ScratchDNN([input_dim, 64, 32, n_classes], activation="relu", init_method="he", seed=42)
        dnn.set_weights(init_weights)
        opt = build_optimizer(opt_name, lr=lr, momentum=0.9)

        t0 = time.perf_counter()
        hist = dnn.fit(X_tr, y_tr, X_va, y_va, optimizer=opt, epochs=60, batch_size=bs)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = dnn.predict(X_te)
        y_proba = dnn.predict_proba(X_te)
        inf_time = time.perf_counter() - t1
        m = evaluate_predictions(y_te, y_pred, y_proba)
        m.update(
            {
                "model": f"DNN – {label}",
                "optimizer": label,
                "lr": lr,
                "batch_size": bs,
                "num_updates": opt.num_updates,
                "train_time_s": train_time,
                "inference_time_s": inf_time,
                "final_train_loss": hist["train_loss"][-1],
                "final_val_loss": hist["val_loss"][-1],
            }
        )
        opt_results.append(m)
        histories[label] = hist

    pd.DataFrame(opt_results).to_csv(OUT_DIR / "optimizer_comparison.csv", index=False)

    # Plot optimizer comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, hist in histories.items():
        axes[0].plot(hist["train_loss"], label=label)
        axes[1].plot(hist["val_acc"], label=label)
    axes[0].set_title("Optimizer Comparison: Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].set_title("Optimizer Comparison: Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "optimizer_comparison.png", dpi=150)
    plt.close()
    return opt_results


def run_activation_and_init_comparison(X_tr, y_tr, X_va, y_va, X_te, y_te):
    input_dim = X_tr.shape[1]
    n_classes = len(LABELS)
    rows = []
    act_histories = {}
    for act in ["sigmoid", "tanh", "relu", "leaky_relu"]:
        act_histories[act] = {}
        for init in ("random", "xavier", "he"):
            dnn = ScratchDNN([input_dim, 64, 32, n_classes], activation=act, init_method=init, seed=42)
            opt = build_optimizer("adam", lr=0.005)
            started = time.perf_counter()
            hist = dnn.fit(X_tr, y_tr, X_va, y_va, optimizer=opt, epochs=60, batch_size=32)
            train_time = time.perf_counter() - started
            started = time.perf_counter()
            predictions = dnn.predict(X_te)
            probabilities = dnn.predict_proba(X_te)
            inference_time = time.perf_counter() - started
            metrics = evaluate_predictions(y_te, predictions, probabilities)
            metrics.update(
                {
                    "activation": act,
                    "init": init,
                    "train_time_s": train_time,
                    "inference_time_s": inference_time,
                    "best_val_accuracy": max(hist["val_acc"]),
                    "val_f1_macro": float(
                        f1_score(y_va, dnn.predict(X_va), average="macro", zero_division=0)
                    ),
                }
            )
            rows.append(metrics)
            act_histories[act][init] = hist

    pd.DataFrame(rows).to_csv(OUT_DIR / "activation_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for act, init_histories in act_histories.items():
        for init, hist in init_histories.items():
            axes[0].plot(hist["val_acc"], label=f"{act} / {init}")
            axes[1].plot(hist["val_loss"], label=f"{act} / {init}")
    axes[0].set(title="Activation and Initialization: Validation Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set(title="Activation and Initialization: Validation Loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "activation_comparison.png", dpi=150)
    plt.close()


def run_hyperparameter_tuning(X_tr, y_tr, X_va, y_va):
    input_dim = X_tr.shape[1]
    rng = np.random.default_rng(42)
    space = {
        "n_layers": [1, 2, 3],
        "neurons": [16, 32, 64, 128],
        "lr": [0.01, 0.001, 0.0001],
        "batch_size": [16, 32, 64],
        "activation": ["sigmoid", "tanh", "relu", "leaky_relu"],
        "init_method": ["random", "xavier", "he"],
        "optimizer": ["minibatch", "momentum", "rmsprop", "adam"],
        "momentum": [0.8, 0.9, 0.99],
        "epochs": [50, 100],
    }
    trials = []
    best_cfg = None

    for i in range(16):
        nl = int(rng.choice(space["n_layers"]))
        nh = int(rng.choice(space["neurons"]))
        lr = float(rng.choice(space["lr"]))
        bs = int(rng.choice(space["batch_size"]))
        act = str(rng.choice(space["activation"]))
        init_method = str(rng.choice(space["init_method"]))
        optimizer_name = str(rng.choice(space["optimizer"]))
        momentum = float(rng.choice(space["momentum"]))
        epochs = int(rng.choice(space["epochs"]))
        dims = [input_dim] + [nh] * nl + [len(LABELS)]
        dnn = ScratchDNN(dims, activation=act, init_method=init_method, seed=42 + i)
        opt = build_optimizer(optimizer_name, lr=lr, momentum=momentum)
        hist = dnn.fit(
            X_tr, y_tr, X_va, y_va, optimizer=opt, epochs=epochs, batch_size=bs,
            early_stopping=True, patience=10,
        )
        val_f1 = float(f1_score(y_va, dnn.predict(X_va), average="macro", zero_division=0))
        cfg = {
            "trial": i + 1,
            "n_layers": nl,
            "neurons": nh,
            "lr": lr,
            "batch_size": bs,
            "activation": act,
            "init_method": init_method,
            "optimizer": optimizer_name,
            "momentum": momentum,
            "epoch_limit": epochs,
            "epochs_trained": len(hist["train_loss"]),
            "best_val_f1_macro": val_f1,
        }
        trials.append(cfg)
        if best_cfg is None or val_f1 > best_cfg["best_val_f1_macro"]:
            best_cfg = cfg

    trials_df = pd.DataFrame(trials)
    trials_df.to_csv(OUT_DIR / "hyperparameter_tuning.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.scatterplot(data=trials_df, x="lr", y="best_val_f1_macro", hue="optimizer", ax=axes[0])
    axes[0].set_xscale("log")
    axes[0].set_title("Learning Rate vs Validation Macro-F1")
    sns.boxplot(data=trials_df, x="batch_size", y="best_val_f1_macro", ax=axes[1])
    axes[1].set_title("Batch Size vs Validation Macro-F1")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "lr_batchsize_comparison.png", dpi=150)
    plt.close()
    if best_cfg is None:
        raise RuntimeError("Hyperparameter search produced no valid configurations.")
    return best_cfg


def run_regularization_study(X_tr, y_tr, X_va, y_va, X_te, y_te, best_cfg):
    input_dim = X_tr.shape[1]
    dims = [input_dim] + [best_cfg["neurons"]] * best_cfg["n_layers"] + [len(LABELS)]

    reg_configs = [
        ("No Regularization", 0.0, 0.0, 0.0, False),
        ("L1 (1e-3)", 1e-3, 0.0, 0.0, False),
        ("L2 (1e-2)", 0.0, 1e-2, 0.0, False),
        ("Inverted Dropout (0.3)", 0.0, 0.0, 0.3, False),
        ("Early Stopping", 0.0, 0.0, 0.0, True),
        ("L2 + Dropout + EarlyStop", 0.0, 1e-2, 0.3, True),
    ]

    reg_rows = []
    histories = {}
    best_dnn = None
    best_val_f1 = -1.0

    for name, l1, l2, dr, es in reg_configs:
        dnn = ScratchDNN(
            dims,
            activation=best_cfg["activation"],
            init_method=best_cfg["init_method"],
            l1_lambda=l1,
            l2_lambda=l2,
            dropout_rate=dr,
            seed=42,
        )
        opt = build_optimizer(
            best_cfg["optimizer"],
            lr=best_cfg["lr"],
            momentum=best_cfg["momentum"],
        )
        t0 = time.perf_counter()
        hist = dnn.fit(
            X_tr, y_tr, X_va, y_va, optimizer=opt, epochs=100, batch_size=best_cfg["batch_size"],
            early_stopping=es, patience=12,
        )
        train_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        y_pred = dnn.predict(X_te)
        y_proba = dnn.predict_proba(X_te)
        inf_time = time.perf_counter() - t1
        m = evaluate_predictions(y_te, y_pred, y_proba)
        val_f1 = float(f1_score(y_va, dnn.predict(X_va), average="macro", zero_division=0))
        m.update(
            {
                "regularization": name,
                "val_f1_macro": val_f1,
                "epochs_trained": len(hist["train_loss"]),
                "train_time_s": train_time,
                "inference_time_s": inf_time,
            }
        )
        reg_rows.append(m)
        histories[name] = hist
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_dnn = (name, dnn, m)

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(OUT_DIR / "regularization_comparison.csv", index=False)

    if best_dnn is None:
        raise RuntimeError("Regularization study produced no candidate model.")
    best_name, _, _ = best_dnn
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(histories["No Regularization"]["train_loss"], label="Train Loss (No Reg)")
    axes[0].plot(histories["No Regularization"]["val_loss"], label="Val Loss (No Reg)")
    axes[0].set_title("Overfitting Analysis: Without Regularization")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(histories[best_name]["train_loss"], label="Train Loss (Validation-Selected)")
    axes[1].plot(histories[best_name]["val_loss"], label="Val Loss (Validation-Selected)")
    axes[1].set_title(f"Overfitting Analysis: Best Validation Macro-F1 ({best_name})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "overfitting_analysis.png", dpi=150)
    plt.close()

    # Regularization bar chart
    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=reg_df, x="regularization", y="f1_macro")
    plt.title("Regularization Techniques Comparison (Test Macro F1)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "regularization_comparison.png", dpi=150)
    plt.close()

    return best_dnn


def generate_final_comparisons(ml_results, opt_results, best_dnn_tuple, X_te, y_te, test_df):
    best_name, best_dnn, best_metrics = best_dnn_tuple
    best_entry = dict(best_metrics)
    best_entry["model"] = f"DNN – Best ({best_name})"

    all_rows = ml_results + opt_results + [best_entry]
    comp_df = pd.DataFrame(all_rows)[
        ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc_ovr", "train_time_s", "inference_time_s"]
    ]
    comp_df.to_csv(OUT_DIR / "final_model_comparison.csv", index=False)

    # ML vs DNN performance plot
    plt.figure(figsize=(11, 5))
    sns.barplot(data=comp_df, x="model", y="f1_macro")
    plt.title("ML vs. Scratch DNN Performance (Test Macro F1)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ml_vs_dnn_performance.png", dpi=150)
    plt.close()

    # Training time comparison plot
    plt.figure(figsize=(11, 5))
    sns.barplot(data=comp_df, x="model", y="train_time_s")
    plt.title("Training Time Comparison (Seconds)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "training_time_comparison.png", dpi=150)
    plt.close()

    # Show each model's confusion matrix on the same independent test set.
    n_columns = 4
    n_rows = (len(all_rows) + n_columns - 1) // n_columns
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(4 * n_columns, 3.8 * n_rows))
    for axis, row in zip(axes.flat, all_rows):
        sns.heatmap(
            np.asarray(row["confusion_matrix"]),
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=LABELS,
            yticklabels=LABELS,
            ax=axis,
        )
        axis.set(title=row["model"], xlabel="Predicted", ylabel="Actual")
    for axis in axes.flat[len(all_rows):]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(OUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close(figure)

    # Error analysis export
    y_pred = best_dnn.predict(X_te)
    err_df = test_df.copy()
    err_df["predicted"] = [LABELS[i] for i in y_pred]
    err_df["correct"] = err_df["label"] == err_df["predicted"]
    err_df["under_triage"] = [
        LABEL_TO_ID[predicted] < LABEL_TO_ID[actual]
        for actual, predicted in zip(err_df["label"], err_df["predicted"])
    ]
    err_df["over_triage"] = [
        LABEL_TO_ID[predicted] > LABEL_TO_ID[actual]
        for actual, predicted in zip(err_df["label"], err_df["predicted"])
    ]
    err_df[~err_df["correct"]].to_csv(OUT_DIR / "error_analysis_misclassified.csv", index=False)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, val_df, test_df = load_splits()
    plot_class_distribution(train_df, val_df, test_df)
    save_dataset_profile(train_df, val_df, test_df)

    X_tr, X_va, X_te, ml_results = run_feature_and_ml_experiments(train_df, val_df, test_df)
    y_tr = train_df["label_id"].to_numpy()
    y_va = val_df["label_id"].to_numpy()
    y_te = test_df["label_id"].to_numpy()

    opt_results = run_optimizer_comparison(X_tr, y_tr, X_va, y_va, X_te, y_te)
    run_activation_and_init_comparison(X_tr, y_tr, X_va, y_va, X_te, y_te)
    best_cfg = run_hyperparameter_tuning(X_tr, y_tr, X_va, y_va)
    best_dnn_tuple = run_regularization_study(X_tr, y_tr, X_va, y_va, X_te, y_te, best_cfg)
    generate_final_comparisons(ml_results, opt_results, best_dnn_tuple, X_te, y_te, test_df)

    with open(OUT_DIR / "best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(best_cfg, f, indent=2)
    print(f"All UCS551 experiments completed. Results saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
