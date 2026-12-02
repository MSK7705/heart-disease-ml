"""Nested repeated CV: is sigmoid really better than isotonic here?

Outer 5-fold x 5 repeats (25 held-out folds). C is tuned by an inner 5-fold
grid INSIDE each outer train split, so nothing from the held-out fold leaks -
this also gives an honest accuracy estimate, unlike the single holdout.
Methods are compared PAIRED: same folds, same splits, same tuned C.
"""
import sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, GridSearchCV
from sklearn.metrics import (brier_score_loss, log_loss, roc_auc_score,
                             average_precision_score)

URL = "https://huggingface.co/datasets/buio/heart-disease/resolve/main/heart.csv"
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else URL)
X, y = df.drop(columns="target"), df.target.to_numpy()
cat = [c for c in X.columns if X[c].dtype == object]
pipe = make_pipeline(
    ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat)], remainder="passthrough"),
    StandardScaler(with_mean=False), LogisticRegression(max_iter=5000))

METHODS = ["uncalibrated", "sigmoid", "isotonic"]
rows, Cs = [], []
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
for i, (tr, te) in enumerate(cv.split(X, y)):
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
    gs = GridSearchCV(pipe, {"logisticregression__C": np.logspace(-3, 2, 12)},
                      cv=5, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)
    Cs.append(gs.best_params_["logisticregression__C"])
    for m in METHODS:
        est = gs.best_estimator_ if m == "uncalibrated" else \
            CalibratedClassifierCV(gs.best_estimator_, method=m, cv=5).fit(Xtr, ytr)
        p = est.predict_proba(Xte)[:, 1]
        rows.append(dict(fold=i, method=m, brier=brier_score_loss(yte, p),
                         logloss=log_loss(yte, p, labels=[0, 1]),
                         auc=roc_auc_score(yte, p), ap=average_precision_score(yte, p)))
    print(f"\rfold {i+1}/25", end="", flush=True)

r = pd.DataFrame(rows)
print(f"\n\nC chosen per outer fold: median {np.median(Cs):.4g}, "
      f"{len(set(Cs))} distinct value(s) across 25 folds\n")
agg = r.groupby("method")[["brier", "logloss", "auc", "ap"]].agg(["mean", "std"])
print("nested CV, 25 held-out folds (mean +/- std):")
for m in METHODS:
    a = agg.loc[m]
    print(f"  {m:<13} Brier {a[('brier','mean')]:.4f}+/-{a[('brier','std')]:.4f}"
          f"   log loss {a[('logloss','mean')]:.4f}"
          f"   ROC-AUC {a[('auc','mean')]:.4f}   AP {a[('ap','mean')]:.4f}")

print("\npaired per-fold differences (negative Brier diff = first method better):")
piv = r.pivot(index="fold", columns="method", values="brier")
for a, b in [("sigmoid", "isotonic"), ("sigmoid", "uncalibrated"), ("isotonic", "uncalibrated")]:
    d = piv[a] - piv[b]
    t = stats.wilcoxon(piv[a], piv[b])
    print(f"  {a} - {b}: mean {d.mean():+.4f}  {a} wins {int((d<0).sum())}/25 folds"
          f"  (Wilcoxon p={t.pvalue:.4f})")
