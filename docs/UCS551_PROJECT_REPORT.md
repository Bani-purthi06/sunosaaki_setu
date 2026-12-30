# UCS551 Mini Project Report: Suno Sakhi (`sunosaaki_setu`)

## 1. Problem Statement & Objectives
Suno Sakhi (`sunosaaki_setu`) is a multilingual women's health query triage system for Indian languages (**English**, **Hindi**, **Marathi**, and **Hinglish**). Given a user query related to menstrual, sexual, or pregnancy health, the system classifies it into one of three urgency levels:
- `general_guidance`
- `prompt_assessment`
- `emergency`

> **Note:** Academic prototype. Not medical advice. Not for real patients.

## 2. Dataset & Preprocessing (Tasks 1 & 2)
- **Splits**: Train (256), Validation (52), Test (52) — stored in `data/processed/`.
- **Preprocessing**: Shared normalization pipeline in `src/preprocessing.py` (HTML/URL/mention removal, emoji demojiization, lowercasing, repeated-character normalization).
- **Distribution**: See `results/ucs551/class_distribution.png`.

## 3. Feature Extraction & Traditional ML (Tasks 3 & 4)
- **Feature Representations**: Bag of Words (`CountVectorizer`) and TF-IDF (`TfidfVectorizer` with sublinear TF, 1–2 n-grams).
- **Dimensionality Reduction / Feature Selection**: `SelectKBest(chi2)`, `SelectKBest(mutual_info_classif)`, and `TruncatedSVD` (recorded in `results/ucs551/feature_and_ml_comparison.csv`).
- **Models (5-fold Stratified `GridSearchCV`)**: KNN, Decision Tree, Random Forest, Naive Bayes, Logistic Regression, and Linear SVM.

## 4. Scratch Deep Neural Network & Optimizers (Tasks 5–8)
Implemented strictly in **pure NumPy** without PyTorch, TensorFlow, Keras, JAX, or scikit-learn's `MLPClassifier`:
- `src/scratch_dnn.py`: Configurable hidden layers/neurons, Random/Xavier/He initialization, Sigmoid/Tanh/ReLU/Leaky ReLU activations, Softmax/Sigmoid output, Binary/Categorical Cross-Entropy, manual backpropagation, mini-batch training, L1/L2 regularization, **Inverted Dropout**, and **Early Stopping**.
- `src/scratch_optimizers.py`: `BatchGD`, `SGD`, `MiniBatchGD`, `MomentumGD`, `RMSProp`, and `Adam`.

### Best Hyperparameters (Random Search)
- **Hidden Layers**: 1 (`128` neurons)
- **Activation**: `leaky_relu` (He init)
- **Learning Rate**: `0.005`
- **Batch Size**: `32`
- **Best Validation Accuracy**: `0.8654`

## 5. Comparative Test Results (Task 9)

| Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Train Time (s) | Inference Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| KNN | 0.6731 | 0.6558 | 0.6662 | 0.8009 | 0.076 | 0.0031 |
| Decision Tree | 0.5577 | 0.4985 | 0.5198 | 0.6365 | 0.149 | 0.0006 |
| Random Forest | 0.6346 | 0.6072 | 0.6234 | 0.7636 | 3.950 | 0.0275 |
| Logistic Regression | 0.6731 | 0.6516 | 0.6707 | 0.8233 | 0.127 | 0.0006 |
| SVM | 0.6923 | 0.6704 | 0.6881 | — | 0.071 | 0.0004 |
| Naive Bayes | 0.6538 | 0.6583 | 0.6710 | 0.8458 | 0.051 | 0.0003 |
| DNN – Batch GD | 0.6346 | 0.5229 | 0.5481 | 0.8459 | 0.351 | 0.0004 |
| DNN – SGD | 0.6731 | 0.6510 | 0.6668 | 0.8113 | 4.070 | 0.0003 |
| DNN – Mini-Batch GD | 0.6731 | 0.6574 | 0.6722 | 0.8190 | 0.431 | 0.0003 |
| DNN – Momentum | 0.6538 | 0.6350 | 0.6515 | 0.8184 | 0.589 | 0.0002 |
| DNN – RMSProp | 0.6731 | 0.6575 | 0.6707 | 0.7758 | 0.665 | 0.0003 |
| DNN – Adam | 0.6731 | 0.6623 | 0.6761 | 0.8148 | 1.288 | 0.0004 |
| **DNN – Best (L2 + Dropout + EarlyStop)** | **0.7115** | **0.6974** | **0.7166** | **0.8365** | **0.473** | **0.0006** |

## 6. Generated Visualizations (`results/ucs551/`)
- `class_distribution.png`
- `optimizer_comparison.png`
- `activation_comparison.png`
- `lr_batchsize_comparison.png`
- `overfitting_analysis.png`
- `regularization_comparison.png`
- `ml_vs_dnn_performance.png`
- `training_time_comparison.png`
- `confusion_matrices.png`

## 7. Notebooks & Tests
- `notebooks/01_eda_and_preprocessing.ipynb`
- `notebooks/02_traditional_ml.ipynb`
- `notebooks/03_scratch_dnn.ipynb`
- `notebooks/04_comparative_analysis.ipynb`
- `tests/test_scratch_dnn.py` (21 unit tests passing, including numerical gradient check)
