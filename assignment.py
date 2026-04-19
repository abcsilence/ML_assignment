"""Machine Learning Pipeline: Class Imbalance vs SMOTE (Random Forest)

Dataset: synthetic_imbalanced_dataset.csv

This script demonstrates:
- How class imbalance impacts model performance
- Why accuracy can be misleading
- How SMOTE can improve minority-class recall/F1

Requirements:
- pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn

Run:
    python assignment.py

Outputs:
- Console prints for each step
- Plots saved to ./plots (and also shown if you run interactively)
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from imblearn.over_sampling import SMOTE


warnings.filterwarnings("ignore")


# ----------------------------
# Config
# ----------------------------
DATA_PATH = "synthetic_imbalanced_dataset.csv"
TARGET_COL = "target"
RANDOM_STATE = 42
TEST_SIZE = 0.2
PLOTS_DIR = "plots"

# Random Forest hyperparameters: keep simple + stable for beginners
RF_PARAMS = {
    "n_estimators": 300,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "class_weight": None,  # we want to show the effect of imbalance as-is
}


# ----------------------------
# Helpers
# ----------------------------
def ensure_dir(path: str) -> None:
    """Create a directory if it doesn't exist."""

    os.makedirs(path, exist_ok=True)


def save_or_show(fig: plt.Figure, filename: str) -> None:
    """Save figure to ./plots and also display it (safe in notebooks/interactive)."""

    ensure_dir(PLOTS_DIR)
    out_path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.show()


def class_distribution(y: pd.Series) -> pd.DataFrame:
    """Return count + percentage per class."""

    counts = y.value_counts().sort_index()
    pct = (counts / counts.sum() * 100).round(2)
    return pd.DataFrame({"count": counts, "percentage": pct})


def plot_class_distribution(y: pd.Series, title: str, filename: str) -> None:
    """Bar chart of class distribution."""

    # value_counts() can keep the original Series name (e.g., 'target') as the index name.
    # reset_index() will then create a column with that name (not always 'index').
    # We'll standardize it to a stable 'class' column for plotting.
    dist = class_distribution(y).reset_index()
    first_col = dist.columns[0]
    dist = dist.rename(columns={first_col: "class"})

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=dist, x="class", y="count", ax=ax, palette="viridis")
    ax.set_title(title)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")

    # Annotate counts on top of bars for clarity
    for p in ax.patches:
        ax.annotate(
            f"{int(p.get_height())}",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
            xytext=(0, 3),
            textcoords="offset points",
        )

    plt.tight_layout()
    save_or_show(fig, filename)


def evaluate_model(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    label: str,
) -> dict:
    """Evaluate a classifier and print beginner-friendly metrics."""

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    # Using binary-average metrics (positive class = 1)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    return {
        "label": label,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
    }


def plot_confusion_matrix(cm: np.ndarray, title: str, filename: str) -> None:
    """Plot a confusion matrix heatmap."""

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    save_or_show(fig, filename)


# ----------------------------
# STEP 1: Load Dataset
# ----------------------------
print("\n## STEP 1: Load Dataset")

df = pd.read_csv(DATA_PATH)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nBasic statistics (describe):")
print(df.describe(include="all").transpose())


# Basic validation (beginner-friendly checks)
if TARGET_COL not in df.columns:
    raise ValueError(f"Expected target column '{TARGET_COL}' not found in dataset.")

if df.isna().any().any():
    print("\nNote: Missing values detected. Dropping rows with missing values for simplicity.")
    df = df.dropna().copy()


# ----------------------------
# STEP 2: Data Exploration
# ----------------------------
print("\n## STEP 2: Data Exploration")

y_all = df[TARGET_COL]

dist_all = class_distribution(y_all)
print("\nClass distribution (count & percentage):")
print(dist_all)

plot_class_distribution(
    y_all,
    title="Class Distribution (Original / Imbalanced)",
    filename="01_class_distribution_imbalanced.png",
)


# ----------------------------
# STEP 3: Prepare Data
# ----------------------------
print("\n## STEP 3: Prepare Data")

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,  # important for imbalanced data
)

print(f"Train shape: X={X_train.shape}, y={y_train.shape}")
print(f"Test shape : X={X_test.shape}, y={y_test.shape}")

print("\nTrain class distribution:")
print(class_distribution(y_train))

print("\nTest class distribution:")
print(class_distribution(y_test))


# ----------------------------
# STEP 4: Model WITHOUT SMOTE
# ----------------------------
print("\n## STEP 4: Model WITHOUT SMOTE")

rf_imbalanced = RandomForestClassifier(**RF_PARAMS)
rf_imbalanced.fit(X_train, y_train)

results_imbalanced = evaluate_model(
    rf_imbalanced,
    X_test,
    y_test,
    label="Random Forest (Imbalanced Training Data / NO SMOTE)",
)

plot_confusion_matrix(
    results_imbalanced["confusion_matrix"],
    title="Confusion Matrix: Random Forest (No SMOTE)",
    filename="02_confusion_matrix_no_smote.png",
)


# ----------------------------
# STEP 5: Apply SMOTE (train only)
# ----------------------------
print("\n## STEP 5: Apply SMOTE")

# SMOTE creates synthetic samples in feature space for minority class.
# IMPORTANT: apply SMOTE *only* to training data to avoid leaking information.
smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("\nNew class distribution after SMOTE (training data only):")
print(class_distribution(pd.Series(y_train_smote)))

plot_class_distribution(
    pd.Series(y_train_smote),
    title="Class Distribution (After SMOTE on Training Set)",
    filename="03_class_distribution_smote_train.png",
)


# ----------------------------
# STEP 6: Model WITH SMOTE
# ----------------------------
print("\n## STEP 6: Model WITH SMOTE")

rf_smote = RandomForestClassifier(**RF_PARAMS)
rf_smote.fit(X_train_smote, y_train_smote)

results_smote = evaluate_model(
    rf_smote,
    X_test,
    y_test,
    label="Random Forest (Training Data After SMOTE)",
)

plot_confusion_matrix(
    results_smote["confusion_matrix"],
    title="Confusion Matrix: Random Forest (With SMOTE)",
    filename="04_confusion_matrix_with_smote.png",
)


# ----------------------------
# STEP 7: Comparison (table + plot)
# ----------------------------
print("\n## STEP 7: Comparison")

comparison_df = pd.DataFrame(
    [
        {
            "Setting": "No SMOTE",
            "Accuracy": results_imbalanced["accuracy"],
        },
        {
            "Setting": "With SMOTE",
            "Accuracy": results_smote["accuracy"],
        },
    ]
)

print("\nMetrics comparison table:")
print(comparison_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# Accuracy-only visualization (as requested)
fig, ax = plt.subplots(figsize=(6.5, 4))
sns.barplot(data=comparison_df, x="Setting", y="Accuracy", ax=ax, palette="Set2")
ax.set_title("Accuracy Before vs After SMOTE (Random Forest)")
ax.set_xlabel("")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1.0)

for p in ax.patches:
    ax.annotate(
        f"{p.get_height():.3f}",
        (p.get_x() + p.get_width() / 2, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=10,
        xytext=(0, 3),
        textcoords="offset points",
    )

plt.tight_layout()
save_or_show(fig, "05_accuracy_comparison.png")


# ----------------------------
# STEP 8: Feature Importance
# ----------------------------
print("\n## STEP 8: Feature Importance")

importances = pd.Series(rf_smote.feature_importances_, index=X.columns).sort_values(ascending=False)

print("\nTop feature importances (from RF trained with SMOTE):")
print(importances.head(10).to_string())

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=importances.values, y=importances.index, ax=ax, palette="mako")
ax.set_title("Feature Importance (Random Forest trained with SMOTE)")
ax.set_xlabel("Importance")
ax.set_ylabel("Feature")
plt.tight_layout()
save_or_show(fig, "06_feature_importance.png")


# ----------------------------
# STEP 9: Insights
# ----------------------------
print("\n## STEP 9: Insights")

acc_no_smote = float(comparison_df.loc[comparison_df["Setting"] == "No SMOTE", "Accuracy"].iloc[0])
acc_smote = float(comparison_df.loc[comparison_df["Setting"] == "With SMOTE", "Accuracy"].iloc[0])
acc_delta = acc_smote - acc_no_smote

print(
    "\nWhy class imbalance is a problem:\n"
    "- When one class dominates (here: many 0s, few 1s), a model can get high accuracy by mostly predicting the majority class.\n"
    "- That means the minority class (often the 'important' class, like fraud=1 or disease=1) can be missed.\n"
)

print(
    "Why accuracy alone is misleading:\n"
    "- Accuracy counts all correct predictions equally.\n"
    "- In an imbalanced dataset, predicting only the majority class can still produce a deceptively high accuracy.\n"
    "- Precision/Recall/F1 focus on the minority class performance (class=1 in this script).\n"
)

print(
    "How SMOTE improved performance:\n"
    "- SMOTE synthesizes new minority-class training samples by interpolating between existing minority samples.\n"
    "- This makes the classifier see more minority patterns during training, which typically increases recall for class=1.\n"
)

print(
    "Accuracy change (before vs after SMOTE):\n"
    f"- Accuracy (No SMOTE):  {acc_no_smote:.4f}\n"
    f"- Accuracy (With SMOTE): {acc_smote:.4f}\n"
    f"- Delta: {acc_delta:+.4f}\n\n"
    "Important note: even if accuracy changes only a little, SMOTE often improves minority-class Recall/F1 the most.\n"
    "You can see that effect directly in the classification reports printed above.\n"
)

print("\nDone. Plots saved under: ./plots")
