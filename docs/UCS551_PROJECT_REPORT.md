# UCS551 Mini Project Report: Balanced Marathi News Classification

## 1. Problem Statement & Objectives
3-class **Marathi News Headline Classification** (`entertainment`, `sports`, `state`) comparing traditional machine learning models against a **Deep Neural Network (DNN) implemented 100% from scratch in pure NumPy**, evaluating feature representations, dimensionality reduction, optimization algorithms, activation functions, weight initializations, hyperparameter tuning, and regularization.

## 2. Final Balanced Dataset (Tasks 1 & 2)
- **Source:** `mlexplorer008/marathi_news_classification` (Hugging Face)
- **Raw → Deduplicated:** 12,092 → 12,073 unique non-empty headlines (`state`: 7,540, `entertainment`: 3,314, `sports`: 1,219)
- **Final Balanced CSV:** [data/marathi_news_balanced.csv](file:///C:/Users/hp/Desktop/Projects/sunosaaki_setu/data/marathi_news_balanced.csv) (**3,657 rows**, **1,219 per class**, exact **33.33%** balance, 1.0 MB)
- **Old unbalanced `data/ucs551_raw/` and `data/ucs551_processed/` folders removed.**
- **Stratified Splits (70% / 15% / 15%):** Train (2,559) / Validation (549) / Test (549)

## 3. End-to-End Notebook
- [UCS551_End_to_End_Comparison.ipynb](file:///C:/Users/hp/Desktop/Projects/sunosaaki_setu/UCS551_End_to_End_Comparison.ipynb) — **17 cells, 1.18 MB**, fully executed with all outputs, DataFrames, plots, confusion matrices, ROC curves, error analysis, summary, and live inference function embedded inline (modeled after `AQI_CNN_LSTM (1).ipynb`).

## 4. Key Experimental Results (Balanced Test Set, N=549)

| Model | Type | Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| **Naive Bayes (Multinomial)** | Traditional ML | **0.8397** | **0.8394** | **0.8394** | 0.9496 | 0.250 |
| Naive Bayes (Complement) | Traditional ML | **0.8397** | 0.8390 | 0.8390 | 0.9524 | 0.227 |
| Linear SVM | Traditional ML | 0.8379 | 0.8372 | 0.8372 | 0.9515 | 0.796 |
| DNN – Best (No Regularization) | Scratch DNN | 0.8270 | 0.8269 | 0.8269 | 0.9383 | 13.030 |
| Logistic Regression | Traditional ML | 0.8270 | 0.8267 | 0.8267 | **0.9529** | 1.423 |
| DNN – L2 + Dropout + EarlyStop | Scratch DNN | 0.8251 | 0.8246 | 0.8246 | 0.9413 | 3.238 |
| DNN – Adam | Scratch DNN | 0.8233 | 0.8235 | 0.8235 | 0.9369 | 4.939 |
| DNN – Mini-Batch GD | Scratch DNN | 0.8233 | 0.8234 | 0.8234 | 0.9422 | 1.565 |
| DNN – RMSProp | Scratch DNN | 0.8233 | 0.8232 | 0.8232 | 0.9387 | 2.371 |
| DNN – SGD | Scratch DNN | 0.8233 | 0.8232 | 0.8232 | 0.9344 | 22.172 |
| DNN – Momentum | Scratch DNN | 0.8197 | 0.8178 | 0.8178 | 0.9404 | 2.129 |
| Random Forest | Traditional ML | 0.7978 | 0.7984 | 0.7984 | 0.9241 | 11.641 |
| KNN | Traditional ML | 0.7905 | 0.7903 | 0.7903 | 0.9256 | 6.800 |
| Decision Tree | Traditional ML | 0.6995 | 0.7006 | 0.7006 | 0.8095 | 4.329 |
| DNN – Batch GD | Scratch DNN | 0.3388 | 0.1783 | 0.1783 | 0.8597 | 1.072 |

### Key Takeaways
1. **Balanced Metrics:** `Accuracy ≈ Macro F1 ≈ Weighted F1` across models confirms genuine 3-class balance with zero majority-class bias.
2. **Regularization Impact:** Combining `L2 + Inverted Dropout (p=0.4) + Early Stopping` reduced the overfitting gap from **+14.86%** to **+12.01%**, raised validation accuracy from **84.52% → 85.61%**, boosted ROC-AUC to **0.9413**, and cut training time **4×** (`13.03s → 3.24s`).
3. **Hyperparameter Tuning:** Random Search found `3×128 tanh (Xavier) + RMSProp (lr=0.001, bs=32)` achieving **86.70% validation accuracy**.
