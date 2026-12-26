
# ============================================================
# CREDIT CARD FRAUD DETECTION
# Models: Logistic Regression and Random Forest
# ============================================================


# 1. IMPORT LIBRARIES

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.inspection import permutation_importance


# 2. LOAD AND CLEAN DATA

df = pd.read_csv("creditcard.csv")

print("Original dataset shape:", df.shape)

# Remove duplicate transactions
df = df.drop_duplicates()

print("Cleaned dataset shape:", df.shape)

print("\nClass distribution:")
print(df["Class"].value_counts())


# 3. SEPARATE FEATURES AND TARGET

X = df.drop("Class", axis=1)
y = df["Class"]


# 4. SPLIT DATA INTO TRAINING, VALIDATION AND TESTING

# First, separate the test dataset
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Divide the remaining data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\nTraining:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# 5. FUNCTION FOR THRESHOLD SELECTION

def find_best_threshold(model, X_val, y_val):

    val_prob = model.predict_proba(X_val)[:, 1]

    thresholds = [
        0.1, 0.2, 0.3, 0.4, 0.5,
        0.6, 0.7, 0.8, 0.9
    ]

    best_threshold = 0.5
    best_f1 = -1

    print("\nThreshold Comparison")
    print("Threshold | Precision | Recall | F1-score")

    for t in thresholds:

        predictions = (val_prob >= t).astype(int)

        precision = precision_score(
            y_val, predictions, zero_division=0
        )

        recall = recall_score(y_val, predictions)

        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        print(
            f"{t:9.1f} | {precision:.4f}    | "
            f"{recall:.4f} | {f1:.4f}"
        )

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    print("\nSelected threshold:", best_threshold)
    print("Best validation F1-score:", round(best_f1, 4))

    return best_threshold


# ============================================================
# 6. LOGISTIC REGRESSION
# ============================================================

print("\n========== LOGISTIC REGRESSION ==========")

# Create a pipeline with scaling and Logistic Regression
lr_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train using only training data
lr_model.fit(X_train, y_train)

print("Logistic Regression training completed!")

# Evaluate on validation data
lr_val_pred = lr_model.predict(X_val)

print("\nLogistic Regression Validation Report:")
print(classification_report(y_val, lr_val_pred))

# Select threshold using validation data
lr_threshold = find_best_threshold(
    lr_model, X_val, y_val
)

# Final evaluation on test data
lr_test_prob = lr_model.predict_proba(X_test)[:, 1]

lr_test_pred = (
    lr_test_prob >= lr_threshold
).astype(int)

print("\nLogistic Regression Test Confusion Matrix:")
print(confusion_matrix(y_test, lr_test_pred))

print("\nLogistic Regression Final Test Report:")
print(classification_report(y_test, lr_test_pred))


# ============================================================
# 7. RANDOM FOREST
# ============================================================

print("\n========== RANDOM FOREST ==========")

rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train Random Forest
rf_model.fit(X_train, y_train)

print("Random Forest training completed!")

# Evaluate on validation data
rf_val_pred = rf_model.predict(X_val)

print("\nRandom Forest Validation Report:")
print(classification_report(y_val, rf_val_pred))

# Select threshold using validation data
rf_threshold = find_best_threshold(
    rf_model, X_val, y_val
)

# Final evaluation on test data
rf_test_prob = rf_model.predict_proba(X_test)[:, 1]

rf_test_pred = (
    rf_test_prob >= rf_threshold
).astype(int)

print("\nRandom Forest Test Confusion Matrix:")
print(confusion_matrix(y_test, rf_test_pred))

print("\nRandom Forest Final Test Report:")
print(classification_report(y_test, rf_test_pred))


# ============================================================
# 8. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nBuilt-in Feature Importance:")
print(feature_importance)


# Create images folder if it does not exist
os.makedirs("images", exist_ok=True)


# Plot top 10 features
top_features = feature_importance.head(10)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features - Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    "images/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ============================================================
# 9. PERMUTATION FEATURE IMPORTANCE
# ============================================================

# Custom F1 scorer using the selected Random Forest threshold
def rf_f1_scorer(estimator, X_data, y_true):

    probabilities = estimator.predict_proba(X_data)[:, 1]

    predictions = (
        probabilities >= rf_threshold
    ).astype(int)

    return f1_score(y_true, predictions, zero_division=0)


result = permutation_importance(
    rf_model,
    X_val,
    y_val,
    n_repeats=5,
    random_state=42,
    scoring=rf_f1_scorer,
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "Feature": X_val.columns,
    "Importance": result.importances_mean
})

permutation_df = permutation_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nPermutation Feature Importance:")
print(permutation_df)


# Plot top 10 permutation features
top_permutation = permutation_df.head(10)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=top_permutation,
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Features - Permutation Importance")
plt.xlabel("Mean Decrease in F1 Score")
plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    "images/permutation_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


print("\n========== PROJECT COMPLETED ==========")
