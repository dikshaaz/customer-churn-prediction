import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, auc
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Load Data
df = pd.read_csv("dataset/cleaned_data.csv")

X = df.drop("Churn", axis=1)
y = df["Churn"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models to Compare
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

results = []
roc_values = {}

#  Training + Evaluation
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = auc(fpr, tpr)

    results.append([name, accuracy, precision, recall, f1, auc_score])

    roc_values[name] = (fpr, tpr, auc_score)

    # Confusion Matrix Plot
    plt.figure(figsize=(4,3))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

#  Metrics Table
metrics_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score", "AUC"])
metrics_df.set_index("Model", inplace=True)

print("\n=== Model Performance Comparison ===")
print(metrics_df)

# Bar Chart - Metrics Comparison
metrics_df.plot(kind="bar", figsize=(10,6))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.show()

# Combined ROC Curve
plt.figure(figsize=(10,6))
for name, (fpr, tpr, auc_score) in roc_values.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc_score:.2f})")

plt.plot([0,1], [0,1], "k--")
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# Best Model Based on ALL Metrics (Average Score)
metrics_df["Overall Score"] = metrics_df.mean(axis=1)

print("\n=== Overall Model Scores (Average of All Metrics) ===")
print(metrics_df["Overall Score"])

best_model = metrics_df["Overall Score"].idxmax()
print(f"\n🏆 BEST MODEL BASED ON ALL METRICS: {best_model}")

import joblib

# Save the best model
best_model_object = models[best_model]
joblib.dump(best_model_object, "churn_model.pkl")

print("\nModel has been saved as churn_model.pkl")