"""
Breast Cancer Detection Model Training
Dataset: Wisconsin Breast Cancer Diagnostic Dataset (sklearn built-in)
"""

import numpy as np
import pandas as pd
import joblib
import json
import os
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    accuracy_score, precision_score, recall_score, f1_score
)
import warnings
warnings.filterwarnings('ignore')

# ── Paths (works on Windows, Mac, Linux) ─────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 60)
print("  BREAST CANCER DETECTION MODEL TRAINING")
print("=" * 60)

# ── 1. Load Dataset ───────────────────────────────────────────
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")  # 0=malignant, 1=benign

print(f"\n📦 Dataset loaded:")
print(f"   Samples  : {len(X)}")
print(f"   Features : {X.shape[1]}")
print(f"   Benign   : {(y==1).sum()} ({(y==1).mean()*100:.1f}%)")
print(f"   Malignant: {(y==0).sum()} ({(y==0).mean()*100:.1f}%)")

# Save dataset CSV
df_full = X.copy()
df_full['target'] = y
df_full['diagnosis'] = df_full['target'].map({0: 'Malignant', 1: 'Benign'})
df_full.to_csv(os.path.join(DATA_DIR, 'breast_cancer_dataset.csv'), index=False)
print("\n💾 Dataset saved to data/breast_cancer_dataset.csv")

# ── 2. Train/Test Split ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✂️  Split: {len(X_train)} train / {len(X_test)} test")

# ── 3. Train Multiple Models ──────────────────────────────────
models = {
    "Logistic Regression": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(C=1.0, max_iter=10000, random_state=42))
    ]),
    "Random Forest": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42))
    ]),
    "Gradient Boosting": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42))
    ]),
    "SVM (RBF)": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42))
    ]),
}

results = {}
print("\n🏋️  Training models...\n")

for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='accuracy')

    results[name] = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_prob),
        "cv_mean":   cv_scores.mean(),
        "cv_std":    cv_scores.std(),
    }
    print(f"  ✅ {name:<25} Acc={results[name]['accuracy']:.4f}  AUC={results[name]['roc_auc']:.4f}  CV={results[name]['cv_mean']:.4f}±{results[name]['cv_std']:.4f}")

# ── 4. Select Best Model ──────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['roc_auc'])
best_model = models[best_name]
print(f"\n🏆 Best model: {best_name} (AUC={results[best_name]['roc_auc']:.4f})")

# ── 5. Save Model & Metadata ──────────────────────────────────
# Save all models
for name, pipeline in models.items():
    fname = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    joblib.dump(pipeline, os.path.join(MODEL_DIR, f'{fname}.pkl'))

# Save best model separately
joblib.dump(best_model, os.path.join(MODEL_DIR, 'best_model.pkl'))

# Save feature names & metadata
feature_names = list(data.feature_names)
feature_stats = {
    feat: {
        "min": float(X[feat].min()),
        "max": float(X[feat].max()),
        "mean": float(X[feat].mean()),
        "std": float(X[feat].std()),
    }
    for feat in feature_names
}

metadata = {
    "best_model": best_name,
    "feature_names": feature_names,
    "feature_stats": feature_stats,
    "target_names": list(data.target_names),
    "model_results": {k: {m: round(v, 4) for m, v in v2.items()} for k, v2 in results.items()},
    "dataset_info": {
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "n_benign": int((y==1).sum()),
        "n_malignant": int((y==0).sum()),
    }
}

with open(os.path.join(MODEL_DIR, 'metadata.json'), 'w') as f:
    json.dump(metadata, f, indent=2)

print("\n💾 Saved files:")
print("   model/best_model.pkl")
print("   model/logistic_regression.pkl")
print("   model/random_forest.pkl")
print("   model/gradient_boosting.pkl")
print("   model/svm_rbf.pkl")
print("   model/metadata.json")
print("   data/breast_cancer_dataset.csv")

# ── 6. Final Report ───────────────────────────────────────────
print("\n" + "=" * 60)
print("  MODEL PERFORMANCE REPORT")
print("=" * 60)

y_pred_best = best_model.predict(X_test)
print(f"\n  Best Model : {best_name}")
print(f"  Accuracy   : {results[best_name]['accuracy']*100:.2f}%")
print(f"  Precision  : {results[best_name]['precision']*100:.2f}%")
print(f"  Recall     : {results[best_name]['recall']*100:.2f}%")
print(f"  F1 Score   : {results[best_name]['f1']*100:.2f}%")
print(f"  ROC-AUC    : {results[best_name]['roc_auc']:.4f}")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred_best, target_names=['Malignant', 'Benign']))
print("  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred_best)
print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
print("\n✅ Training complete!")
