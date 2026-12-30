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

from src.ml_pipeline import apply_dim_reduction, build_features, evaluate_predictions, train_and_evaluate_ml
from src.preprocessing import preprocess_text
from src.scratch_dnn import ScratchDNN
from src.scratch_optimizers import build_optimizer

LABELS: list[str] = []
LABEL_TO_ID: dict[str, int] = {}
OUT_DIR = Path("results/ucs551")
DATA_DIR = Path("data/ucs551_processed")


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    global LABELS, LABEL_TO_ID
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    LABELS = sorted(train_df["label"].astype(str).unique().tolist())
    LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
    for df in (train_df, val_df, test_df):
        if "clean_text" not in df.columns:
            df["clean_text"] = df["text"].astype(str).apply(preprocess_text)
        df["label"] = df["label"].astype(str)
        df["label_id"] = df["label"].map(LABEL_TO_ID)
    return train_df, val_df, test_df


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


def run_feature_and_ml_experiments(train_df, val_df, test_df):
    y_train = train_df["label_id"].to_numpy()
    y_test = test_df["label_id"].to_numpy()

    feature_rows = []
    for feat in ["bow", "tfidf"]:
        X_tr, X_va, X_te, _ = build_features(
            train_df["clean_text"].tolist(),
            val_df["clean_text"].tolist(),
            test_df["clean_text"].tolist(),
            method=feat,
            max_features=1000,
        )
        for red in ["none", "chi2", "mutual_info", "svd"]:
            X_tr_r, _, X_te_r = apply_dim_reduction(X_tr, y_train, X_va, X_te, method=red, k=200)
            res = train_and_evaluate_ml(X_tr_r, y_train, X_te_r, y_test, allow_negative=(red == "svd"))
            for r in res:
                feature_rows.append(
                    {
                        "features": feat,
                        "dim_reduction": red,
                        "model": r["model"],
                        "accuracy": r["accuracy"],
                        "f1_macro": r["f1_macro"],
                        "train_time_s": r["train_time_s"],
                    }
                )

    feat_df = pd.DataFrame(feature_rows)
    feat_df.to_csv(OUT_DIR / "feature_and_ml_comparison.csv", index=False)

    # Best traditional ML baseline (TF-IDF, no reduction)
    X_tr, X_va, X_te, vec = build_features(
        train_df["clean_text"].tolist(),
        val_df["clean_text"].tolist(),
        test_df["clean_text"].tolist(),
        method="tfidf",
        max_features=800,
    )
    ml_results = train_and_evaluate_ml(X_tr, y_train, X_te, y_test, allow_negative=False)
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
        inf_time = time.perf_counter() - t1
        y_proba = dnn.predict_proba(X_te)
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
        init = "he" if act in ("relu", "leaky_relu") else "xavier"
        dnn = ScratchDNN([input_dim, 64, 32, n_classes], activation=act, init_method=init, seed=42)
        opt = build_optimizer("adam", lr=0.005)
        hist = dnn.fit(X_tr, y_tr, X_va, y_va, optimizer=opt, epochs=60, batch_size=32)
        m = evaluate_predictions(y_te, dnn.predict(X_te), dnn.predict_proba(X_te))
        m.update({"activation": act, "init": init})
        rows.append(m)
        act_histories[act] = hist

    pd.DataFrame(rows).to_csv(OUT_DIR / "activation_comparison.csv", index=False)

    plt.figure(figsize=(8, 4.5))
    for act, hist in act_histories.items():
        plt.plot(hist["val_acc"], label=act)
    plt.title("Activation Function Comparison (Validation Accuracy)")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "activation_comparison.png", dpi=150)
    plt.close()


def run_hyperparameter_tuning(X_tr, y_tr, X_va, y_va):
    input_dim = X_tr.shape[1]
    rng = np.random.default_rng(42)
    space = {
        "n_layers": [1, 2, 3],
        "neurons": [16, 32, 64, 128],
        "lr": [0.01, 0.005, 0.001],
        "batch_size": [16, 32, 64],
        "activation": ["relu", "leaky_relu", "tanh"],
    }
    trials = []
    best_cfg = None
    best_val_acc = -1.0

    for i in range(12):
        nl = int(rng.choice(space["n_layers"]))
        nh = int(rng.choice(space["neurons"]))
        lr = float(rng.choice(space["lr"]))
        bs = int(rng.choice(space["batch_size"]))
        act = str(rng.choice(space["activation"]))
        dims = [input_dim] + [nh] * nl + [len(LABELS)]
        dnn = ScratchDNN(dims, activation=act, init_method="he" if "relu" in act else "xavier", seed=42 + i)
        opt = build_optimizer("adam", lr=lr)
        hist = dnn.fit(X_tr, y_tr, X_va, y_va, optimizer=opt, epochs=60, batch_size=bs)
        val_acc = max(hist["val_acc"])
        cfg = {"trial": i + 1, "n_layers": nl, "neurons": nh, "lr": lr, "batch_size": bs, "activation": act, "best_val_acc": val_acc}
        trials.append(cfg)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = cfg

    trials_df = pd.DataFrame(trials)
    trials_df.to_csv(OUT_DIR / "hyperparameter_tuning.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.barplot(data=trials_df, x="lr", y="best_val_acc", ax=axes[0], errorbar=None)
    axes[0].set_title("Learning Rate vs Validation Accuracy")
    sns.barplot(data=trials_df, x="batch_size", y="best_val_acc", ax=axes[1], errorbar=None)
    axes[1].set_title("Batch Size vs Validation Accuracy")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "lr_batchsize_comparison.png", dpi=150)
    plt.close()
    return best_cfg


def run_regularization_study(X_tr, y_tr, X_va, y_va, X_te, y_te, best_cfg):
    input_dim = X_tr.shape[1]
    dims = [input_dim] + [best_cfg["neurons"]] * best_cfg["n_layers"] + [len(LABELS)]

    reg_configs = [
        ("No Regularization", 0.0, 0.0, 0.0, False),
        ("L1 (1e-3)", 1e-3, 0.0, 0.0, False),
        ("L2 (1e-2)", 0.0, 1e-2, 0.0, False),
        ("Inverted Dropout (0.3)", 0.0, 0.0, 0.3, False),
        ("L2 + Dropout + EarlyStop", 0.0, 1e-2, 0.3, True),
    ]

    reg_rows = []
    histories = {}
    best_dnn = None
    best_f1 = -1.0

    for name, l1, l2, dr, es in reg_configs:
        dnn = ScratchDNN(dims, activation=best_cfg["activation"], init_method="he", l1_lambda=l1, l2_lambda=l2, dropout_rate=dr, seed=42)
        opt = build_optimizer("adam", lr=best_cfg["lr"])
        t0 = time.perf_counter()
        hist = dnn.fit(X_tr, y_tr, X_va, y_va, optimizer=opt, epochs=100, batch_size=best_cfg["batch_size"], early_stopping=es, patience=12)
        train_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        y_pred = dnn.predict(X_te)
        inf_time = time.perf_counter() - t1
        m = evaluate_predictions(y_te, y_pred, dnn.predict_proba(X_te))
        m.update({"regularization": name, "train_time_s": train_time, "inference_time_s": inf_time})
        reg_rows.append(m)
        histories[name] = hist
        if m["f1_macro"] >= best_f1:
            best_f1 = m["f1_macro"]
            best_dnn = (name, dnn, m)

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(OUT_DIR / "regularization_comparison.csv", index=False)

    # Overfitting analysis plot (No Reg vs Best Reg)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(histories["No Regularization"]["train_loss"], label="Train Loss (No Reg)")
    axes[0].plot(histories["No Regularization"]["val_loss"], label="Val Loss (No Reg)")
    axes[0].set_title("Overfitting Analysis: Without Regularization")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(histories["L2 + Dropout + EarlyStop"]["train_loss"], label="Train Loss (Regularized)")
    axes[1].plot(histories["L2 + Dropout + EarlyStop"]["val_loss"], label="Val Loss (Regularized)")
    axes[1].set_title("Overfitting Analysis: L2 + Dropout + Early Stopping")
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

    # Confusion matrix for best DNN
    cm = np.array(best_metrics["confusion_matrix"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
    plt.title(f"Confusion Matrix: {best_entry['model']}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close()

    # Error analysis export
    y_pred = best_dnn.predict(X_te)
    err_df = test_df.copy()
    err_df["predicted"] = [LABELS[i] for i in y_pred]
    err_df["correct"] = err_df["label"] == err_df["predicted"]
    err_df[~err_df["correct"]].to_csv(OUT_DIR / "error_analysis_misclassified.csv", index=False)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, val_df, test_df = load_splits()
    plot_class_distribution(train_df, val_df, test_df)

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
