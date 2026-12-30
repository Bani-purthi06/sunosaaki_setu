# UCS551: Conversational AI: Accelerated Data Science

## Lab Assignment / Mini Project

### End-to-End Data Science Pipeline using Machine Learning and Deep Neural

### Networks

## 1. Problem statement

Identify a real-world classification problem, preferably involving an Indian regional language such as Punjabi, Hindi, Bengali, Tamil, Telugu, Marathi or Gujarati. Collect and annotate a dataset, perform exploratory data analysis and preprocessing, and develop machine learning and deep learning models for the identified problem. Students are required to implement a **Deep Neural Network (DNN) from scratch**, experiment with different activation functions, optimization algorithms and regularization techniques, and compare its performance with traditional machine learning models. The objective is not merely to achieve high classification accuracy but also to investigate the impact of different design choices on model performance, convergence, computational efficiency and generalization capability.

## 2. Project requirements

### Task 1: Data collection and annotation

- Identify a real-world problem and clearly define its objectives.
- Collect data using web scraping, APIs, surveys or other relevant sources.
- Document the data sources, collection methodology and annotation procedure.
- Ensure data privacy, ethical collection and compliance with source usage policies.
### Task 2: Exploratory data analysis and preprocessing

Perform appropriate data analysis and preprocessing, including:

- Identification and handling of missing values, duplicate samples and inconsistent data.
- Analysis of class distribution and statistical properties of the dataset.
- Text normalization, tokenization, removal of irrelevant information and stopword removal, wherever applicable.
- Handling of class imbalance, if required.
- Visualization of important characteristics of the dataset.
- Splitting the dataset into training, validation and testing sets.

-- page 1 --

### Task 3: Feature extraction and dimensionality reduction

Implement and compare at least two feature representation techniques. For text classification problems, the following techniques may be considered:

- Bag of Words (BoW)
- TF-IDF
Investigate the impact of feature selection or dimensionality reduction using techniques such as Chi-square, Mutual Information, PCA or Truncated SVD. Compare the performance of models with and without feature selection or dimensionality reduction. **Task 4: Implementation of traditional machine learning models** Implement at least four suitable machine learning classification algorithms.

**S.No. Machine learning model**

|1|K-Nearest Neighbors|
|---|---|
|2|Decision Tree|
|3|Random Forest|
|4|Naive Bayes|

Students may use Scikit-learn, RAPIDS or other appropriate libraries for implementing machine learning models. Perform hyperparameter tuning using Grid Search, Random Search or an equivalent approach with cross-validation on the training data. **Task 5: Deep Neural Network implementation from scratch** Implement a fully connected Deep Neural Network using **NumPy without using any deep** **learning framework or automatic differentiation library**. The implementation must include the following components: **Component Implementation requirement** Network architecture Configurable number of hidden layers and neurons Weight initialization Random, Xavier and He initialization Forward propagation Implementation using matrix operations Activation functions Sigmoid, Tanh, ReLU and Leaky ReLU

-- page 2 --

|Output activation|Sigmoid or Softmax|
|---|---|
|Loss functions|Binary or Categorical Cross-Entropy|
|Backward propagation|Manual computation of gradients|
|Parameter updates|Updating weight matrices and bias vectors|
|Mini-batch training|Batch generation, shuffling and training|
|Prediction|Class prediction on unseen data|

Performance monitoring Training and validation loss and accuracy The network should support a configurable architecture so that students do not have to rewrite the entire implementation for different numbers of hidden layers or neurons. **Use of TensorFlow, Keras, PyTorch, JAX or Scikit-learn's MLPClassifier is not permitted for the scratch implementation.**

### Task 6: Implementation and comparison of optimization algorithms

Implement the following optimization algorithms from scratch and investigate their impact on the training process.

|S.No.|Optimization algorithm|
|---|---|
|1|Batch Gradient Descent|
|2|Stochastic Gradient Descent|
|3|Mini-Batch Gradient Descent|
|4|Gradient Descent with Momentum|
|5|RMSProp|
|6|Adam|

Students must compare these algorithms with respect to:

- Convergence rate
- Training time
- Number of parameter updates
- Training and validation loss
- Classification performance
- Stability of the training process
Use the same network architecture, initial weights and dataset partitions for controlled comparisons. Report the learning rate, batch size and computational budget used in each experiment. **Task 7: Hyperparameter tuning**

-- page 3 --

Investigate the impact of different hyperparameters on the performance of the Deep Neural Network. The following search space is suggested: **Hyperparameter Suggested values**

||Number of hidden layers 1, 2, 3, 4|
|---|---|
||Neurons per hidden layer 16, 32, 64, 128|
|Learning rate|0.1, 0.01, 0.001, 0.0001|
|Batch size|16, 32, 64, 128|
|Number of epochs|50, 100, 200|
|Activation function|Sigmoid, Tanh, ReLU, Leaky ReLU|
|Weight initialization|Random, Xavier, He|
|Optimization algorithm|Mini-Batch GD, Momentum, RMSProp, Adam|
|Momentum coefficient|0.8, 0.9, 0.99|

Students should implement their own hyperparameter tuning procedure for the scratch-based DNN. An exhaustive search over all possible combinations is not required. Students may use Random Search or systematic experimentation to identify an appropriate configuration based on validation performance. **Task 8: Regularization and generalization** Implement and investigate the following techniques from scratch:

- L1 regularization
- L2 regularization
- Inverted dropout
- Early stopping
Analyze the presence of overfitting and underfitting using training and validation learning curves. Compare the performance of the network before and after applying regularization techniques. **Task 9: Performance evaluation and comparative analysis** Evaluate all machine learning and deep learning models on the same independent test dataset using appropriate evaluation metrics:

- Accuracy
- Precision

-- page 4 --

- Recall
- F1-score (Macro and Weighted)
- Confusion matrix
- ROC-AUC, wherever applicable
- Training and inference time
Prepare a comparative analysis of the results obtained using different models. **Suggested result reporting format:** **Model Accuracy Macro F1 Training time Inference time**

||Logistic Regression|—|—|—|—|
|---|---|---|---|---|---|
||Decision Tree Random Forest|— —|— —|— —|— —|
|SVM|DNN – Mini-Batch GD DNN – Momentum DNN – RMSProp DNN – Adam DNN – Best configuration —|— — — — —|— — — — — —|— — — — — —|— — — — — —|
|S.No. 1 2||discussing the possible reasons for misclassification. Project title Punjabi News Classification Punjabi Sentiment Analysis Emotion Detection in|3. Suggested mini project ideas can contribute towards the development of new annotated datasets. Education|Students must also perform error analysis by identifying incorrectly classified samples and The following projects are particularly suitable for low-resource Indian regional languages and Classification labels Politics, Sports, Agriculture, Entertainment, Business, Positive, Negative, Neutral Happiness, Sadness, Anger,||
|3|Regional Languages|Punjabi-English Code-Mixed||Fear, Surprise, Neutral||
|4||Language Identification||Punjabi, English, Code-mixed||

### Possible data sources

Regional news websites Public reviews and comments Public comments and dialogues Public social media text Offensive Language Offensive, Non-offensive Public online comments Detection in Punjabi

-- page 5 --

|6|Agricultural Query|Irrigation, Fertilizers, Crop Diseases, Weather, Market|Agricultural portals and|
|---|---|---|---|
||Classification in Punjabi|Prices|farmer queries|
|7|Intent Classification for a Punjabi Conversational|Admission, Fees, Hostel,|FAQs and manually|
||Agent|Examination, Placement|collected queries|
|8|Punjabi Headline Clickbait Detection|Clickbait, Non-clickbait|Regional news portals|
|9|Question Classification in|Who, What, When, Where,|Educational websites and|
||Hindi or Punjabi|Why, How|FAQs|
||Regional Language Product||E-commerce reviews|
|10 11|Review Classification Punjabi Dialect Identification Majhi, Malwai, Doabi, Puadhi|Positive, Negative, Neutral|where collection is permitted Consented surveys and regional literature|
|12|Punjabi Sentence Type|Declarative, Interrogative,|Regional literature and|
||Classification|Imperative, Exclamatory|educational resources|
|13|Punjabi News Headline Sentiment Classification|Positive, Negative, Neutral|Punjabi newspapers|
|14|Romanized Punjabi Text Classification|Punjabi, Hindi, English, Mixed|Public comments and consented surveys|
|15|Punjabi Handwritten Character Recognition|Gurmukhi characters|Manually collected handwriting samples|
||Punjabi Spam Message||Consented message|
|16|Detection|Spam, Non-spam|collections and public examples|
|17|Regional Language|Electricity, Water, Roads,|Public grievance portals|
||Complaint Classification|Sanitation, Public Transport|and surveys|
||Educational Question||Regional language|
|18||Easy, Moderate, Difficult|textbooks and question|

Difficulty Classification banks

## 4. Recommended projects for regional language research

### Punjabi News Classification

Collect 3,000–5,000 Punjabi news headlines or articles belonging to different categories. Compare word-level and character-level TF-IDF representations using ML and scratch-based DNN models. Difficulty: Easy to moderate · Good data availability **Punjabi Agricultural Query Classification**

-- page 6 --

Develop a dataset of farmer queries and classify them into crop diseases, irrigation, fertilizers, government schemes, weather and market prices. This can subsequently be used as an intent classification module for an agricultural chatbot. Difficulty: Moderate · High societal relevance **Punjabi Dialect Identification** Collect and annotate sentences from Majhi, Malwai, Doabi and Puadhi dialects. Investigate whether character N-grams and neural networks can distinguish dialect-specific linguistic patterns. Difficulty: Advanced · High research potential **Intent Classification for a Regional Language Chatbot** Collect queries in Punjabi or Hindi related to university admissions, academics, examinations, hostels and placements. Include spelling variations, paraphrased queries and code-mixed sentences. Difficulty: Moderate · Direct conversational AI application **Emotion Detection in Punjabi Text** Create a manually annotated dataset of Punjabi sentences representing different emotions. Investigate class imbalance, ambiguous expressions and the limitations of traditional feature representations. Difficulty: Moderate to advanced · High research potential

## 5. Mandatory experimental visualizations

Students must include the following plots in their final report. **Optimizer comparison**

- Mini-batch GD● Momentum● Adam **Overfitting analysis**
- Training loss● Validation loss **Activation function comparison** **ML vs. DNN performance**

-- page 7 --

Illustrative plots only. Students must generate plots using their actual experimental results; the illustrated performance ordering is not an expected outcome. Additional visualizations should include learning rate comparison, batch size comparison, confusion matrices, class distribution, regularization comparison and training time comparison.

## 6. Submission requirements

Each group must submit the following (In a single ZIP file): **Deliverable Description** Raw dataset Original collected data with source information Processed dataset Cleaned and annotated dataset Data collection code Scripts used for API access or web scraping Preprocessing notebook Data cleaning, EDA and feature extraction ML notebook Machine learning implementation and hyperparameter tuning DNN notebook Complete scratch implementation of the neural network Optimization module Scratch implementation of optimization algorithms Experimental results Tables, graphs and comparative analysis Project report Methodology, experiments, observations and conclusions

-- page 8 --
