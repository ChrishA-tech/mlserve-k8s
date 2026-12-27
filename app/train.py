"""Train a LightGBM classifier on synthetic imbalanced data and write a versioned artifact + metrics."""

import json

import joblib
import lightgbm as lgb
from sklearn.datasets import make_classification
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

X, y = make_classification(
    n_samples=60000, n_features=20, n_informative=10, weights=[0.97], flip_y=0.01, random_state=0
)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=0, verbose=-1).fit(
    Xtr, ytr
)
p = m.predict_proba(Xte)[:, 1]
metrics = {
    "model_version": "1.0.0",
    "n_features": 20,
    "pr_auc": round(float(average_precision_score(yte, p)), 4),
    "roc_auc": round(float(roc_auc_score(yte, p)), 4),
    "positive_rate": round(float(y.mean()), 4),
    "note": "synthetic data",
}
joblib.dump(m, "app/model.joblib")
json.dump(metrics, open("app/metrics.json", "w"), indent=1)
print(metrics)
