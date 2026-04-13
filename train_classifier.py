"""
Encrypted Traffic Classification — Phase 3 & 4: ML Training & Evaluation
=========================================================================
Loads traffic_dataset.csv, handles class imbalance using SMOTE,
trains 3 classifiers, evaluates and compares them.

Output files (all saved to D:/Traffic/results/):
    - confusion matrices (PNG)
    - ROC curves (PNG)
    - feature importance plot (PNG)
    - classification report (TXT)
    - best model saved (PKL)

Run:
    pip install imbalanced-learn
    python train_classifier.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection     import train_test_split, cross_val_score
from sklearn.preprocessing       import StandardScaler, label_binarize
from sklearn.ensemble            import RandomForestClassifier
from sklearn.tree                import DecisionTreeClassifier
from sklearn.neighbors           import KNeighborsClassifier
from sklearn.metrics             import (classification_report,
                                         confusion_matrix,
                                         accuracy_score,
                                         roc_curve, auc)
from imblearn.over_sampling      import SMOTE
import joblib

# ── Configuration ─────────────────────────────────────────────────────────────

DATASET_PATH = r"D:\Traffic\traffic_dataset.csv"
RESULTS_DIR  = r"D:\Traffic\results"
os.makedirs(RESULTS_DIR, exist_ok=True)

LABEL_NAMES  = {0: "YouTube", 1: "GMeet", 2: "Download", 3: "Browsing"}
CLASSES      = [0, 1, 2, 3]
RANDOM_STATE = 42

# ── Load & prepare data ───────────────────────────────────────────────────────

print("=" * 60)
print("  Encrypted Traffic Classifier — Training")
print("=" * 60)

df = pd.read_csv(DATASET_PATH)
print(f"\n  Dataset loaded : {df.shape[0]} flows, {df.shape[1]-1} features")

# Class distribution before balancing
print("\n  Class distribution (before SMOTE):")
for lbl, name in LABEL_NAMES.items():
    count = (df["label"] == lbl).sum()
    print(f"    {name:12s}: {count:4d} flows")

X = df.drop("label", axis=1).values
y = df["label"].values

# ── Handle class imbalance with SMOTE ─────────────────────────────────────────

print("\n  Applying SMOTE to balance classes...")
smote   = SMOTE(random_state=RANDOM_STATE)
X_bal, y_bal = smote.fit_resample(X, y)

print("  Class distribution (after SMOTE):")
for lbl, name in LABEL_NAMES.items():
    count = (y_bal == lbl).sum()
    print(f"    {name:12s}: {count:4d} flows")

# ── Train / test split ────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_bal, test_size=0.25, random_state=RANDOM_STATE, stratify=y_bal
)

# Scale features (important for KNN)
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print(f"\n  Train samples : {len(X_train)}")
print(f"  Test samples  : {len(X_test)}")

# ── Define classifiers ────────────────────────────────────────────────────────

models = {
    "Random Forest":   RandomForestClassifier(
                            n_estimators=100,
                            max_depth=None,
                            random_state=RANDOM_STATE,
                            n_jobs=-1
                       ),
    "Decision Tree":   DecisionTreeClassifier(
                            max_depth=10,
                            random_state=RANDOM_STATE
                       ),
    "K-Nearest Neighbors": KNeighborsClassifier(
                            n_neighbors=5,
                            metric="euclidean",
                            n_jobs=-1
                       ),
}

# ── Train, evaluate, compare ──────────────────────────────────────────────────

results      = {}
report_lines = []

print("\n" + "=" * 60)
print("  Model Training & Evaluation")
print("=" * 60)

for name, model in models.items():
    print(f"\n  [{name}]")

    # Train
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)

    # 5-fold cross-validation on full balanced set
    cv_scores = cross_val_score(model, X_bal, y_bal, cv=5,
                                scoring="accuracy", n_jobs=-1)

    print(f"    Test accuracy   : {acc*100:.2f}%")
    print(f"    CV accuracy     : {cv_scores.mean()*100:.2f}% "
          f"(+/- {cv_scores.std()*100:.2f}%)")

    results[name] = {
        "model":     model,
        "y_pred":    y_pred,
        "acc":       acc,
        "cv_mean":   cv_scores.mean(),
        "cv_std":    cv_scores.std(),
    }

    # Classification report
    report = classification_report(
        y_test, y_pred,
        target_names=[LABEL_NAMES[i] for i in CLASSES]
    )
    report_lines.append(f"\n{'='*50}\n{name}\n{'='*50}\n{report}")
    print(report)

# ── Save classification reports ───────────────────────────────────────────────

report_path = os.path.join(RESULTS_DIR, "classification_reports.txt")
with open(report_path, "w") as f:
    f.write("Encrypted Traffic Classification — Model Reports\n")
    f.write("=" * 50 + "\n")
    for line in report_lines:
        f.write(line + "\n")
print(f"\n  Reports saved → {report_path}")

# ── Plot confusion matrices ───────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=[LABEL_NAMES[i] for i in CLASSES],
        yticklabels=[LABEL_NAMES[i] for i in CLASSES]
    )
    ax.set_title(f"{name}\nAccuracy: {res['acc']*100:.1f}%")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
cm_path = os.path.join(RESULTS_DIR, "confusion_matrices.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Confusion matrices saved → {cm_path}")

# ── Plot ROC curves ───────────────────────────────────────────────────────────

y_test_bin = label_binarize(y_test, classes=CLASSES)
colors      = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("ROC Curves (One-vs-Rest) — All Models", fontsize=14,
             fontweight="bold")

for ax, (name, res) in zip(axes, results.items()):
    model = res["model"]
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
    else:
        # fallback for models without probability support
        from sklearn.preprocessing import label_binarize
        y_score = label_binarize(res["y_pred"], classes=CLASSES)

    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i], lw=2,
                label=f"{LABEL_NAMES[cls]} (AUC={roc_auc:.2f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(name)
    ax.legend(loc="lower right", fontsize=8)

plt.tight_layout()
roc_path = os.path.join(RESULTS_DIR, "roc_curves.png")
plt.savefig(roc_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  ROC curves saved → {roc_path}")

# ── Feature importance (Random Forest only) ───────────────────────────────────

rf_model     = results["Random Forest"]["model"]
feature_names = df.drop("label", axis=1).columns.tolist()
importances  = rf_model.feature_importances_
indices      = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(
    range(len(importances)),
    importances[indices],
    color=["#2196F3" if i < 5 else "#90CAF9" for i in range(len(importances))]
)
ax.set_xticks(range(len(importances)))
ax.set_xticklabels(
    [feature_names[i] for i in indices],
    rotation=45, ha="right", fontsize=10
)
ax.set_title("Feature Importance — Random Forest", fontsize=13,
             fontweight="bold")
ax.set_ylabel("Importance Score")
ax.set_xlabel("Feature")

# Annotate top 5
for i in range(5):
    ax.text(i, importances[indices[i]] + 0.002,
            f"{importances[indices[i]]:.3f}",
            ha="center", fontsize=8, color="#0D47A1")

plt.tight_layout()
fi_path = os.path.join(RESULTS_DIR, "feature_importance.png")
plt.savefig(fi_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Feature importance saved → {fi_path}")

# ── Model comparison bar chart ────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 5))
model_names = list(results.keys())
cv_means    = [results[m]["cv_mean"] * 100 for m in model_names]
cv_stds     = [results[m]["cv_std"]  * 100 for m in model_names]
test_accs   = [results[m]["acc"]     * 100 for m in model_names]

x = np.arange(len(model_names))
w = 0.35
ax.bar(x - w/2, cv_means,   w, yerr=cv_stds, capsize=5,
       label="CV Accuracy",   color="#42A5F5", alpha=0.9)
ax.bar(x + w/2, test_accs,  w,
       label="Test Accuracy", color="#66BB6A", alpha=0.9)

ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Comparison — CV vs Test Accuracy", fontsize=13,
             fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(model_names)
ax.set_ylim([0, 110])
ax.legend()
ax.yaxis.grid(True, linestyle="--", alpha=0.7)

for i, (cv, ta) in enumerate(zip(cv_means, test_accs)):
    ax.text(i - w/2, cv + 1, f"{cv:.1f}%", ha="center", fontsize=9)
    ax.text(i + w/2, ta + 1, f"{ta:.1f}%", ha="center", fontsize=9)

plt.tight_layout()
cmp_path = os.path.join(RESULTS_DIR, "model_comparison.png")
plt.savefig(cmp_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Model comparison saved → {cmp_path}")

# ── Save best model ───────────────────────────────────────────────────────────

best_name  = max(results, key=lambda m: results[m]["cv_mean"])
best_model = results[best_name]["model"]
model_path = os.path.join(RESULTS_DIR, "best_model.pkl")
joblib.dump({"model": best_model, "scaler": scaler,
             "features": feature_names, "labels": LABEL_NAMES}, model_path)

# ── Final summary ─────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  Final Results Summary")
print("=" * 60)
for name, res in results.items():
    marker = " ← best" if name == best_name else ""
    print(f"  {name:25s}: "
          f"Test={res['acc']*100:.2f}%  "
          f"CV={res['cv_mean']*100:.2f}% "
          f"(+/-{res['cv_std']*100:.2f}%){marker}")

print(f"\n  Best model : {best_name}")
print(f"  Saved to   : {model_path}")
print(f"\n  All plots  : {RESULTS_DIR}")
print("\n  Phase 3 & 4 complete.")
print("=" * 60)
