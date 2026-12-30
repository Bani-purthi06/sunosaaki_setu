# UCS551 Mini Project Report: Punjabi News Classification (`mteb/PunjabiNewsClassification`)

## 1. Problem Statement & Objectives
Classify Punjabi regional news articles/headlines (`pa`) using both traditional machine learning models and a **Deep Neural Network (DNN) implemented from scratch in pure NumPy**, comparing feature representations, dimensionality reduction, optimizers, activations, hyperparameters, and regularization techniques.

## 2. Dataset & Preprocessing (Tasks 1 & 2)
- **Source:** `mteb/PunjabiNewsClassification` (Hugging Face, full dataset downloaded with **no row cap** via [download_ucs551_dataset.py](file:///C:/Users/hp/Desktop/Projects/sunosaaki_setu/scripts/download_ucs551_dataset.py)).
- **Size:** **784 unique rows** (raw: 627 train + 157 test; 0 nulls, 0 duplicates).
- **Class Distribution:** Binary (`False`: 670, `True`: 114).
- **Stratified Splits (70% / 15% / 15%):**
  - `data/ucs551_processed/train.csv`: **548 rows**
  - `data/ucs551_processed/validation.csv`: **118 rows**
  - `data/ucs551_processed/test.csv`: **118 rows**
- **Preprocessing:** `src/preprocessing.py` (HTML/URL/mention removal, emoji demojiization, lowercasing, repeated-character normalization).

## 3. Feature Extraction & Traditional ML (Tasks 3 & 4)
- **Features:** Bag of Words (`CountVectorizer`) and TF-IDF (`TfidfVectorizer`, sublinear TF, 1–2 n-grams).
- **Dimensionality Reduction / Feature Selection:** `SelectKBest(chi2)`, `SelectKBest(mutual_info_classif)`, and `TruncatedSVD`.
- **Models (5-fold Stratified `GridSearchCV`):** KNN, Decision Tree, Random Forest, Naive Bayes, Logistic Regression, and Linear SVM.

## 4. Scratch Deep Neural Network & Optimizers (Tasks 5–8)
Pure NumPy implementation (no PyTorch, TensorFlow, Keras, JAX, or `MLPClassifier`):
- [src/scratch_dnn.py](file:///C:/Users/hp/Desktop/Projects/sunosaaki_setu/src/scratch_dnn.py)
- [src/scratch_optimizers.py](file:///C:/Users/hp/Desktop/Projects/sunosaaki_setu/src/scratch_optimizers.py)

### Best Hyperparameters (Random Search)
- **Hidden Layers:** 2 (`128` neurons each)
- **Activation:** `tanh` (Xavier init)
- **Learning Rate:** `0.001`
- **Batch Size:** `64`
- **Best Validation Accuracy:** **`0.9407` (94.07%)**

## 5. Comparative Test Results (Task 9)

| Model | Accuracy | Macro F1 | Weighted F1 | Train Time (s) | Inference Time (s) |
|---|---:|---:|---:|---:|---:|
| KNN | 0.8983 | 0.7938 | 0.8983 | 0.134 | 0.0071 |
| Decision Tree | 0.8559 | 0.7149 | 0.8576 | 0.770 | 0.0007 |
| **Random Forest** | **0.9322** | 0.8271 | **0.9231** | 4.029 | 0.0049 |
| Logistic Regression | 0.9237 | 0.8231 | 0.9181 | 0.077 | 0.0003 |
| SVM | 0.9153 | 0.8192 | 0.9130 | 0.086 | 0.0003 |
| Naive Bayes | 0.9153 | 0.7839 | 0.9038 | 0.059 | 0.0002 |
| DNN – Batch GD | 0.9068 | 0.8311 | 0.9116 | 0.409 | 0.0007 |
| **DNN – SGD** | 0.9237 | **0.8415** | 0.9228 | 6.222 | 0.0004 |
| DNN – Mini-Batch GD | 0.8729 | 0.5707 | 0.8271 | 0.574 | 0.0003 |
| DNN – Momentum | 0.9237 | 0.8329 | 0.9206 | 0.731 | 0.0003 |
| DNN – RMSProp | 0.8983 | 0.8033 | 0.9006 | 1.003 | 0.0004 |
| **DNN – Adam** | 0.9237 | **0.8415** | 0.9228 | 1.280 | 0.0004 |
| DNN – Best (L2 `1e-2`) | 0.9153 | 0.8192 | 0.9130 | 4.511 | 0.0018 |

## 6. Generated Visualizations (`results/ucs551/`)
All 9 mandatory plots and CSV/JSON tables are saved in `results/ucs551/`.
