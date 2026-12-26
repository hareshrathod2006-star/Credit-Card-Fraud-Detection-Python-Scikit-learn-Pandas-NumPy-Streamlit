# Credit Card Fraud Detection Using Machine Learning

## 1. Project Overview

This project focuses on detecting fraudulent credit card transactions using machine learning techniques.

The objective is to build and evaluate classification models that can distinguish between genuine and fraudulent transactions. Since fraudulent transactions represent a very small proportion of the dataset, the project also explores the challenges of working with imbalanced data.

Two machine learning algorithms are implemented and compared:

- Logistic Regression
- Random Forest Classifier

## 2. Dataset

The project uses a credit card transaction dataset containing 284,807 transactions and 31 columns.

**Dataset features:**
- `Time`: Time elapsed between the first transaction and the given transaction.
- `V1` to `V28`: Anonymized features obtained using Principal Component Analysis (PCA).
- `Amount`: Transaction amount.
- `Class`: Target variable.

**Target variable:**
- `0` – Genuine transaction
- `1` – Fraudulent transaction

The dataset is highly imbalanced, with fraudulent transactions representing a very small proportion of all transactions.

*Dataset source: [(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?utm_source=chatgpt.com)]*

## 3. Data Cleaning and Preprocessing

The following preprocessing steps were performed:

- Checked for missing values.
- Identified and removed duplicate records.
- Separated input features and target variable.
- Divided the data into training, validation and testing sets.

After removing 1,081 duplicate records, the cleaned dataset contained 283,726 transactions.

### Train, Validation and Test Split

| Dataset | Percentage | Number of records |
|---|---:|---:|
| Training | 60% | 170,235 |
| Validation | 20% | 56,745 |
| Testing | 20% | 56,746 |

Stratified splitting was used to maintain the proportion of genuine and fraudulent transactions across the three datasets.

## 4. Exploratory Data Analysis (EDA)

Exploratory analysis was performed to understand the dataset and identify patterns.

The analysis included:

- Distribution of genuine and fraudulent transactions.
- Statistical analysis of transaction amounts.
- Comparison of transaction amounts across classes.
- Feature distribution analysis using boxplots.
- Correlation analysis between features and the target variable.

## 5. Machine Learning Models

### Logistic Regression

Logistic Regression was implemented as the baseline classification model.

StandardScaler was used to standardize the input features, and class weighting was applied to address class imbalance.

### Random Forest Classifier

A Random Forest Classifier was implemented as the second model.

The model used 100 decision trees and balanced class weights.

Random Forest does not require feature scaling in this implementation.

## 6. Model Evaluation

The models were evaluated using:

- Precision
- Recall
- F1-score
- Accuracy
- Confusion Matrix

Because the dataset is highly imbalanced, precision, recall and F1-score for the fraud class were given particular attention.

### Threshold Tuning

Instead of relying only on the default classification threshold of 0.5, different thresholds were evaluated using the validation dataset.

The selected thresholds were:

- Logistic Regression: 0.9
- Random Forest: 0.6

The test dataset was kept separate for final evaluation.

### Final Test Results

| Metric (Fraud Class) | Logistic Regression | Random Forest |
|---|---:|---:|
| Precision | 22.10% | 97.10% |
| Recall | 84.21% | 70.53% |
| F1-score | 35.01% | 81.71% |

### Random Forest Confusion Matrix

| | Predicted Genuine | Predicted Fraud |
|---|---:|---:|
| Actual Genuine | 56,649 | 2 |
| Actual Fraud | 28 | 67 |

Random Forest achieved a higher fraud-class precision and F1-score on the test dataset, while Logistic Regression achieved higher recall.

This demonstrates the trade-off between detecting more fraudulent transactions and reducing false alarms.

## 7. Feature Importance

Two feature importance techniques were explored.

### Built-in Random Forest Feature Importance

The model identified V14, V4, V10, V17 and V12 as its five most important features.

![Random Forest Feature Importance](images/feature_importance.png)

### Permutation Feature Importance

Permutation importance was used to measure the decrease in F1-score when individual features were randomly shuffled.

The five highest-ranked features were V12, V14, V11, V3 and V4.

![Permutation Feature Importance](images/permutation_importance.png)

Both techniques highlighted V12 and V14 as important features, although their rankings differed.

Note: Permutation importance was calculated using the default prediction threshold of 0.5, rather than the selected final threshold of 0.6.

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## 9. Key Learnings

Through this project, I explored:

- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Handling imbalanced datasets.
- Training classification models.
- Understanding precision, recall and F1-score.
- Threshold selection using validation data.
- Evaluating models using confusion matrices.
- Understanding model feature importance.

## 10. Limitations

- The PCA-transformed features V1–V28 are anonymized, so their original real-world meanings are unavailable.
- The selected classification thresholds are based on validation F1-score and may not represent the best operating point for every banking application.
- The project uses a publicly available dataset and does not represent a production-ready fraud detection system.

## 11. Conclusion

This project demonstrates an end-to-end machine learning workflow for credit card fraud detection.

Among the two models evaluated, Random Forest achieved the stronger test F1-score and precision, while Logistic Regression achieved higher fraud recall.

The project also explores feature importance techniques to better understand which input features influence the model's predictions.
