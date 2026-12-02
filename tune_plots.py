"""Tuning + calibration + plots on top of heart_ml.py's setup.

Picks C by CV ROC-AUC, calibrates the probabilities (Platt vs isotonic, chosen
by out-of-fold Brier), then picks the decision threshold on out-of-fold
probabilities (not the holdout) as the strictest cutoff that still catches
RECALL_TARGET of sick patients. Saves heart_report.png.
"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_predict
from sklearn.metrics import (roc_curve, precision_recall_curve, roc_auc_score,
                             average_precision_score, recall_score, precision_score,
                             brier_score_loss, log_loss, classification_report,
                             confusion_matrix)

RECALL_TARGET = 0.90   # miss at most 1 in 10 sick patients

URL = "https://huggingface.co/datasets/buio/heart-disease/resolve/main/heart.csv"
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else URL)
X, y = df.drop(columns="target"), df.target
cat = [c for c in X.columns if X[c].dtype == object]
pipe = make_pipeline(
    ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat)], remainder="passthrough"),
    StandardScaler(with_mean=False), LogisticRegression(max_iter=5000))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
oof = lambda m: cross_val_predict(m, Xtr, ytr, cv=5, method="predict_proba")[:, 1]

# 1. hyperparameter
gs = GridSearchCV(pipe, {"logisticregression__C": np.logspace(-3, 2, 12)},
                  cv=5, scoring="roc_auc").fit(Xtr, ytr)
best = gs.best_estimator_
print(f"best C = {gs.best_params_['logisticregression__C']:.4g}   CV ROC-AUC = {gs.best_score_:.3f}")

# 2. calibration - compare out-of-fold Brier, lower is better
cands = {"uncalibrated": best,
         "sigmoid": CalibratedClassifierCV(best, method="sigmoid", cv=5),
         "isotonic": CalibratedClassifierCV(best, method="isotonic", cv=5)}
oofs = {k: oof(m) for k, m in cands.items()}
print("\nout-of-fold calibration (train):")
for k, o in oofs.items():
    print(f"  {k:<13} Brier={brier_score_loss(ytr, o):.4f}  log loss={log_loss(ytr, o):.4f}"
          f"  ROC-AUC={roc_auc_score(ytr, o):.3f}")
pick = sys.argv[2] if len(sys.argv) > 2 else min(          # argv[2] forces the method
    ("sigmoid", "isotonic"), key=lambda k: brier_score_loss(ytr, oofs[k]))
model = cands[pick].fit(Xtr, ytr)
print(f"-> using {pick}")

# 3. threshold, chosen out-of-fold on calibrated train probabilities:
# strictest cutoff that still hits the recall target (F2 just floored at the
# grid edge - it wants to flag nearly everyone).
grid = np.linspace(0.01, 0.99, 99)
rec = np.array([recall_score(ytr, oofs[pick] > t) for t in grid])
prec = np.array([precision_score(ytr, oofs[pick] > t, zero_division=1) for t in grid])
ok = np.flatnonzero(rec >= RECALL_TARGET)
thr = grid[ok[-1]]
print(f"tuned threshold = {thr:.2f} (out-of-fold recall {rec[ok[-1]]:.3f}, "
      f"precision {prec[ok[-1]]:.3f}, target recall {RECALL_TARGET})")

p, praw = model.predict_proba(Xte)[:, 1], best.predict_proba(Xte)[:, 1]
for label, t in [("default 0.50", 0.5), (f"tuned {thr:.2f}", thr)]:
    print(f"\n=== holdout @ {label} ===")
    print(classification_report(yte, p > t, target_names=["no disease", "disease"],
                                digits=3, zero_division=0))
    print("[[TN FP][FN TP]]:\n", confusion_matrix(yte, p > t))
print(f"\nholdout ROC-AUC {roc_auc_score(yte, p):.3f}  avg precision {average_precision_score(yte, p):.3f}")
print(f"holdout Brier: uncalibrated {brier_score_loss(yte, praw):.4f} -> {pick} {brier_score_loss(yte, p):.4f}")

# 4. plots
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
fpr, tpr, _ = roc_curve(yte, p)
ax[0, 0].plot(fpr, tpr, lw=2, label=f"AUC={roc_auc_score(yte,p):.3f}")
ax[0, 0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0, 0].legend()
ax[0, 0].set(title="ROC (holdout)", xlabel="false positive rate", ylabel="true positive rate")

pr, rc, _ = precision_recall_curve(yte, p)
ax[0, 1].plot(rc, pr, lw=2, label=f"AP={average_precision_score(yte,p):.3f}")
ax[0, 1].axhline(yte.mean(), ls="--", c="k", lw=.8, label="baseline")
ax[0, 1].legend(); ax[0, 1].set(title="Precision-Recall (holdout)", xlabel="recall", ylabel="precision")

ax[0, 2].plot([0, 1], [0, 1], "k--", lw=.8, label="perfect")
for k, o in oofs.items():                      # out-of-fold: 227 rows, less noisy than 76
    fo, mp = calibration_curve(ytr, o, n_bins=8, strategy="quantile")
    ax[0, 2].plot(mp, fo, "o-", lw=2, label=f"{k} (Brier {brier_score_loss(ytr,o):.3f})")
ax[0, 2].legend(fontsize=8)
ax[0, 2].set(title="Reliability (out-of-fold, train)", xlabel="predicted probability",
             ylabel="observed fraction with disease")

ax[1, 0].plot(grid, rec, lw=2, label="recall")
ax[1, 0].plot(grid, prec, lw=2, label="precision")
ax[1, 0].axhline(RECALL_TARGET, c="k", ls="--", lw=.8, label=f"target recall {RECALL_TARGET}")
ax[1, 0].axvline(thr, c="r", ls="--", label=f"tuned {thr:.2f}")
ax[1, 0].axvline(0.5, c="gray", ls=":", label="default 0.50")
ax[1, 0].legend(fontsize=8); ax[1, 0].set(title=f"Recall/precision vs threshold ({pick}, out-of-fold)",
                                          xlabel="threshold", ylabel="score")

names = best[0].get_feature_names_out()
coef = best[-1].coef_[0]
o = np.argsort(np.abs(coef))[-12:]
ax[1, 1].barh([n.split("__")[-1] for n in names[o]], coef[o],
              color=np.where(coef[o] > 0, "#c0392b", "#2980b9"))
ax[1, 1].axvline(0, c="k", lw=.8)
ax[1, 1].set(title="Logistic weights (red = raises risk)", xlabel="standardised coefficient")

bins = np.linspace(0, 1, 26)
ax[1, 2].hist(praw, bins, alpha=.6, label="uncalibrated")
ax[1, 2].hist(p, bins, alpha=.6, label=pick)
ax[1, 2].axvline(0.5, c="k", ls=":", lw=.8)
ax[1, 2].legend(); ax[1, 2].set(title="Holdout probability spread", xlabel="predicted probability",
                                ylabel="patients")
fig.tight_layout(); fig.savefig("heart_report.png", dpi=130)
print("\nwrote heart_report.png")

assert gs.best_score_ > 0.8 and grid[0] < thr < grid[-1]
assert brier_score_loss(ytr, oofs[pick]) < brier_score_loss(ytr, oofs["uncalibrated"])
