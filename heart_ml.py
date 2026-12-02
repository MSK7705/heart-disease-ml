"""Heart disease prediction - UCI Cleveland via Hugging Face (datasets/buio/heart-disease).
Target: 0 = no disease, 1 = disease. Pure sklearn, CPU, no GPU needed.
"""
import sys
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

URL = "https://huggingface.co/datasets/buio/heart-disease/resolve/main/heart.csv"
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else URL)
print(f"rows={len(df)} cols={len(df.columns)}  positives={df.target.sum()}")

X, y = df.drop(columns="target"), df.target
cat = [c for c in X.columns if X[c].dtype == object]          # 'thal' is text
prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat)],
                         remainder="passthrough")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

for name, clf in [("LogisticRegression", make_pipeline(prep, StandardScaler(with_mean=False),
                                                       LogisticRegression(max_iter=2000))),
                  ("RandomForest", make_pipeline(prep, RandomForestClassifier(n_estimators=300,
                                                                              random_state=0)))]:
    cv = cross_val_score(clf, X, y, cv=5, scoring="roc_auc")
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    print(f"\n=== {name} ===")
    print(f"5-fold CV ROC-AUC: {cv.mean():.3f} +/- {cv.std():.3f}   holdout ROC-AUC: {roc_auc_score(yte, p):.3f}")
    print(classification_report(yte, p > 0.5, target_names=["no disease", "disease"], digits=3))
    print("confusion matrix [[TN FP][FN TP]]:\n", confusion_matrix(yte, p > 0.5))

assert cv.mean() > 0.75, "model worse than expected for this dataset - check data"
