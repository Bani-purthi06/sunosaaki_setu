# UCS551 Mini Project Report: Suno Sakhi Multilingual Health-Query Triage

## 1. Problem statement

Suno Sakhi classifies a women's-health query into one of three urgency levels:
`general_guidance`, `prompt_assessment`, or `emergency`. It is a triage prototype, not a
diagnostic or treatment system. The application returns a fixed next step and retains
monotonic safety rules that can raise, but never lower, urgency.

The coursework experiments compare conventional text classifiers with a fully connected
Deep Neural Network implemented with NumPy from scratch. Existing BiLSTM and multilingual
transformer models remain part of the application model benchmark; the coursework runner's
scratch-DNN comparisons are separate from safety-rule post-processing.

## 2. Dataset, collection and annotation

The experiment uses the repository's `symptoms.csv`, with columns `text`, `label`, `lang`,
and `group`. The documented dataset contains 360 utterances: 90 scenarios represented in
English, Hindi, Marathi and Hinglish, with 30 scenarios per urgency class. Translations of
the same scenario share a group ID.

The repository does not yet document the sentences' authorship, collection/consent process,
or clinical label-review procedure. These details must be established by the project team;
they are not inferred here. No patient-level identifiers are part of the documented schema.
Clinical review, especially of emergency examples and spoken replies, remains pending.

## 3. Exploration, cleaning and data split

The runner validates required columns, missing values, known labels, group-label consistency,
empty normalized text and duplicate normalized utterances. It uses the shared `clean_text`
function without lowercasing, preserving the existing model-preprocessing convention. The
data profile and class/language distribution plot are written to `results/ucs551/`.
No stopword list is applied: common negations and urgency words must remain available to the
classifiers. Word tokenization is handled by each vectorizer.

The outer split uses seven-fold `StratifiedGroupKFold`: one fold for test, one for validation
and the remaining folds for training. Group IDs are checked for overlap. Model selection for
traditional classifiers uses five-fold stratified group cross-validation on training data.
Text vectorization and feature selection are inside each cross-validation pipeline, preventing
vocabulary or feature-selection leakage between folds. The independent test set is used only
to report model comparisons; hyperparameter and regularization selection use validation data.

## 4. Representations, feature selection and traditional models

The suite compares Bag of Words and TF-IDF word n-grams, with no reduction, Chi-square,
Mutual Information, or Truncated SVD. Hyperparameters are tuned using macro-F1 and grouped
cross-validation. It includes the four required coursework classifiers—K-Nearest Neighbors,
Decision Tree, Random Forest and Multinomial Naive Bayes—plus Logistic Regression and Linear
SVM. Naive Bayes is omitted only for SVD outputs, which can contain negative values.

## 5. Scratch NumPy DNN

The existing `src/scratch_dnn.py` implementation provides configurable fully connected
layers, random/Xavier/He initialization, sigmoid/tanh/ReLU/Leaky ReLU hidden activations,
softmax output, categorical cross-entropy, manual backpropagation, mini-batch shuffling,
prediction, dropout, L1/L2 penalties and early stopping. It does not use a deep-learning
framework or automatic differentiation.

The experiment runner compares Batch Gradient Descent, SGD, Mini-Batch Gradient Descent,
Momentum, RMSProp and Adam with a shared architecture, initial weights and data partitions.
It also compares activation/initialization pairs and performs seeded random search over
architecture, learning rate, batch size, activation, initialization and optimizer. Search
trials (50 or 100 maximum epochs) are selected by validation macro-F1. Regularization studies
include L1, L2, inverted dropout, early stopping and a combined configuration.

## 6. Evaluation and safety interpretation

For each evaluated configuration, the runner records accuracy, macro precision/recall,
macro-F1, weighted-F1, confusion matrix, one-vs-rest ROC-AUC when supported, training time
and inference time. The optimizer study also records learning rate, batch size, number of
parameter updates and final train/validation loss. Misclassified examples include actual and
predicted urgency plus under-triage and over-triage indicators.
Traditional-model training time includes grouped cross-validation and final refitting; DNN
training time covers its configured training epochs.

All reported coursework metrics are model-only. The production safety rules are not folded
into the experimental predictions. Emergency recall and false reassurance are important
application concerns, but this small dataset cannot establish clinical safety or readiness.
An independent clinical review and a substantially larger, consented, scenario-diverse
dataset are required before any real-world use.

## 7. Running the experiments

Install the project's dependencies, then run:

```bash
python run_ucs551_experiments.py
```

The runner writes generated files under `results/ucs551/` (ignored by Git):

- `dataset_profile.json`, `class_distribution.png`
- `feature_and_ml_comparison.csv`, `ml_benchmark.csv`
- `optimizer_comparison.csv` and `optimizer_comparison.png`
- `activation_comparison.csv` and `activation_comparison.png`
- `hyperparameter_tuning.csv`, `best_hyperparameters.json`, `lr_batchsize_comparison.png`
- `regularization_comparison.csv`, `regularization_comparison.png`, `overfitting_analysis.png`
- `final_model_comparison.csv`, `ml_vs_dnn_performance.png`, `training_time_comparison.png`
- `confusion_matrices.png`, `error_analysis_misclassified.csv`

Metric values are intentionally not copied into this source report before the experiment is
run in the target environment. Do not reuse the older Marathi-news report's scores as Suno
Sakhi results. With only 90 scenario groups, all test estimates are preliminary and sensitive
to the particular held-out scenarios.

## 8. Limitations and future work

- The dataset is small and the test set contains only a small number of independent scenarios.
- Dataset provenance, consent and annotation review need to be documented.
- Labels and emergency-language coverage require review by qualified health professionals.
- Text-only experiments do not establish robustness to speech-recognition errors or real calls.
- The classifier always predicts one of the three urgency classes, including for unrelated
  input; the prototype is not a medical adviser.
- Future work should expand the consented multilingual data, add independent clinical review,
  measure group-aware repeated-split uncertainty, and validate the phone workflow with users
  only after safety review.
