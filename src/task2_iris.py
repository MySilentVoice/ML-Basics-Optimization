# src/task2_iris.py
"""
Task 2 — ML Basics & Optimization (Iris dataset)
- Baseline: LogisticRegression (no scaling)
- Improved: StandardScaler + GridSearchCV on regularization C
- Saves: best model (joblib), classification report, confusion matrix plot
"""

import os
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns  # optional, but if not installed you can plot with matplotlib only

# ensure outputs folder exists
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_data():
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    return X, y, feature_names, target_names

def baseline_model(X_train, X_test, y_train, y_test):
    """Train baseline logistic regression (no scaling)."""
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return model, acc, preds

def improved_model_with_scaling_and_grid(X_train, X_test, y_train, y_test):
    """Pipeline: StandardScaler -> LogisticRegression with GridSearch on C"""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=200))
    ])
    param_grid = {
        "clf__C": [0.01, 0.1, 1, 10, 100]
    }
    gs = GridSearchCV(pipe, param_grid, cv=5, n_jobs=-1, scoring="accuracy")
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    preds = best.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return best, acc, preds, gs

def save_classification_report(y_true, y_pred, target_names, path):
    report = classification_report(y_true, y_pred, target_names=target_names)
    with open(path, "w") as f:
        f.write(report)
    print(f"Saved classification report to {path}")

def plot_and_save_confusion_matrix(y_true, y_pred, labels, path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    try:
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
    except Exception:
        plt.imshow(cm, interpolation='nearest')
        plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved confusion matrix to {path}")

def main():
    X, y, feature_names, target_names = load_data()
    # 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Feature names:", feature_names)
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

    # Baseline
    base_model, base_acc, base_preds = baseline_model(X_train, X_test, y_train, y_test)
    print("\n=== Baseline Model ===")
    print("Accuracy (baseline):", round(base_acc, 4))

    # Improved
    best_model, best_acc, best_preds, gs = improved_model_with_scaling_and_grid(X_train, X_test, y_train, y_test)
    print("\n=== Improved Model ===")
    print("Best params:", gs.best_params_)
    print("Accuracy (improved):", round(best_acc, 4))

    # Save outputs
    # 1) Save best model
    model_path = os.path.join(OUTPUT_DIR, "task2_iris_best_model.joblib")
    joblib.dump(best_model, model_path)
    print("Saved best model to", model_path)

    # 2) Save classification report (improved model)
    report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    save_classification_report(y_test, best_preds, target_names, report_path)

    # 3) Save confusion matrix plot
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plot_and_save_confusion_matrix(y_test, best_preds, target_names, cm_path)

    # Print comparison
    print("\n=== Comparison ===")
    print(f"Baseline accuracy: {base_acc:.4f}")
    print(f"Improved accuracy: {best_acc:.4f}")
    print(f"Delta (improved - baseline): {best_acc - base_acc:+.4f}")

if __name__ == "__main__":
    main()
