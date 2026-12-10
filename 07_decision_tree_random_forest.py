# Harsha Vardhini Periyasswami | 002904647
# Decision tree and random forest predicting the K-means labels.

from __future__ import annotations
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CLUSTER_FEATS = ["HbA1c", "SBP", "DBP", "BMI", "Waist", "TotalChol", "HDL"]

# the target is the K-means group, so high accuracy is expected
df = pd.read_csv(OUT / "kmeans_labels.csv")
ycol = "cluster_baseline"

df = df.dropna(subset=CLUSTER_FEATS + [ycol]).copy()
X = df[CLUSTER_FEATS].values
y = df[ycol].astype(int).values
print(f"n={len(df)}")
print("group sizes:", dict(zip(*np.unique(y, return_counts=True))))

models = {
    "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
cv_preds = {}

for name, clf in models.items():
    print(f"\n{name}")
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    clf.fit(Xtr, ytr)
    hold_pred = clf.predict(Xte)
    hold_acc = accuracy_score(yte, hold_pred)
    cm_hold = confusion_matrix(yte, hold_pred)

    cv_out = cross_validate(clf, X, y, cv=cv, scoring="accuracy", return_estimator=True)
    cv_acc = cv_out["test_score"]
    cv_pred = cross_val_predict(clf, X, y, cv=cv)
    cm_cv = confusion_matrix(y, cv_pred)
    cv_preds[name] = (y, cv_pred, cm_cv)

    clf.fit(X, y)
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=CLUSTER_FEATS).sort_values(ascending=False)
    else:
        imp = pd.Series(np.nan, index=CLUSTER_FEATS)

    print(f"Holdout accuracy: {hold_acc:.3f}")
    print(f"5-fold CV accuracy: {cv_acc.mean():.3f} +/- {cv_acc.std():.3f}")
    print("Holdout confusion matrix (rows=true, cols=pred):")
    print(cm_hold)
    print("CV confusion matrix:")
    print(cm_cv)
    print("Feature importance:")
    print(imp.round(3).to_string())

    rows.append({
        "model": name,
        "holdout_acc": hold_acc,
        "cv_acc_mean": float(cv_acc.mean()),
        "cv_acc_sd": float(cv_acc.std()),
        "top_feature": imp.index[0],
        "top_feature_importance": float(imp.iloc[0]),
    })

    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm_cv, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted group")
    plt.ylabel("K-means group")
    plt.title(f"{name} confusion matrix (5-fold CV)")
    plt.tight_layout()
    fname = "14_dt_confusion_cv.png" if name == "DecisionTree" else "15_rf_confusion_cv.png"
    plt.savefig(FIG / fname, dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    imp.plot(kind="bar", color="steelblue")
    plt.ylabel("importance")
    plt.title(f"{name} feature importance")
    plt.tight_layout()
    fname = "16_dt_importance.png" if name == "DecisionTree" else "04_rf_importance.png"
    plt.savefig(FIG / fname, dpi=150)
    plt.close()

    if name == "RandomForest":
        imp.to_csv(OUT / "rf_feature_importance.csv")
    else:
        imp.to_csv(OUT / "dt_feature_importance.csv")

    report = classification_report(y, cv_pred, digits=3)
    (OUT / f"{name.lower()}_classification_report.txt").write_text(report, encoding="utf-8")

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "label_reproduction_models.csv", index=False)
print("\nSaved label_reproduction_models.csv")
