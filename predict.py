"""
python3 predict.py --age 63 --sex 1 --cp 4 --trestbps 145 --chol 233 --fbs 1 --restecg 2 --thalach 150 --exang 0 --oldpeak 2.3 --slope 3 --ca 0 --thal reversible
"""
"""Predict heart disease risk for one patient.

    python3 predict.py                       # prompts for each field
    python3 predict.py --age 63 --sex 1 ...  # all 13 flags, no prompting

Trains once and caches the fitted model in model.pkl; delete that file to
retrain (e.g. after changing heart.csv or RECALL_TARGET).

NOT A MEDICAL DEVICE - see the caveats in README.md.
"""
import argparse, os, sys
import numpy as np, pandas as pd, joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.metrics import recall_score

DATA, CACHE, RECALL_TARGET = "heart.csv", "model.pkl", 0.90

# name: (prompt, parser, validator, help shown on bad input)
NUM = lambda lo, hi: (lambda v: lo <= v <= hi, f"a number from {lo} to {hi}")
FIELDS = {
    "age":      ("Age in years", float, *NUM(18, 100)),
    "sex":      ("Sex (1=male, 0=female)", int, *NUM(0, 1)),
    "cp":       ("Chest pain type (1=typical angina, 2=atypical, 3=non-anginal, 4=asymptomatic)", int, *NUM(1, 4)),
    "trestbps": ("Resting blood pressure, mm Hg", float, *NUM(80, 220)),
    "chol":     ("Serum cholesterol, mg/dl", float, *NUM(100, 600)),
    "fbs":      ("Fasting blood sugar > 120 mg/dl (1=yes, 0=no)", int, *NUM(0, 1)),
    "restecg":  ("Resting ECG (0=normal, 1=ST-T abnormality, 2=LV hypertrophy)", int, *NUM(0, 2)),
    "thalach":  ("Maximum heart rate achieved", float, *NUM(60, 220)),
    "exang":    ("Exercise-induced angina (1=yes, 0=no)", int, *NUM(0, 1)),
    "oldpeak":  ("ST depression induced by exercise", float, *NUM(0, 10)),
    "slope":    ("Slope of peak exercise ST segment (1=up, 2=flat, 3=down)", int, *NUM(1, 3)),
    "ca":       ("Major vessels coloured by fluoroscopy (0-3)", int, *NUM(0, 3)),
    "thal":     ("Thallium stress test (normal / fixed / reversible)", str,
                 lambda v: v in ("normal", "fixed", "reversible"), "normal, fixed or reversible"),
}


def train(path=DATA):
    """Fit the calibrated model and pick the threshold; same recipe as tune_plots.py."""
    df = pd.read_csv(path)
    X, y = df.drop(columns="target"), df.target
    cat = [c for c in X.columns if X[c].dtype == object]
    pipe = make_pipeline(
        ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat)], remainder="passthrough"),
        StandardScaler(with_mean=False), LogisticRegression(max_iter=5000))
    best = GridSearchCV(pipe, {"logisticregression__C": np.logspace(-3, 2, 12)},
                        cv=5, scoring="roc_auc").fit(X, y).best_estimator_
    model = CalibratedClassifierCV(best, method="sigmoid", cv=5)
    oof = cross_val_predict(model, X, y, cv=5, method="predict_proba")[:, 1]
    grid = np.linspace(0.01, 0.99, 99)
    ok = np.flatnonzero([recall_score(y, oof > t) >= RECALL_TARGET for t in grid])
    return dict(model=model.fit(X, y), threshold=float(grid[ok[-1]]), columns=list(X.columns))


def get_model():
    if not os.path.exists(CACHE):
        print(f"training (first run, ~5s) -> {CACHE}", file=sys.stderr)
        joblib.dump(train(), CACHE)
    return joblib.load(CACHE)


def ask(name):
    prompt, parse, valid, hint = FIELDS[name]
    while True:
        raw = input(f"  {prompt}: ").strip().lower()
        try:
            v = parse(raw)
        except ValueError:
            print(f"    -> not a number, expected {hint}")
            continue
        if valid(v):
            return v
        print(f"    -> out of range, expected {hint}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, (prompt, parse, _, _) in FIELDS.items():
        ap.add_argument(f"--{name}", type=parse, help=prompt)
    a = vars(ap.parse_args())

    missing = [k for k, v in a.items() if v is None]
    if missing and len(missing) < len(FIELDS):
        ap.error("give either ALL 13 fields as flags, or none (to be prompted). "
                 f"Missing: {', '.join(missing)}")
    if missing:
        print("Enter the patient's details (Ctrl-C to quit):")
        a = {k: ask(k) for k in FIELDS}
    else:
        for k, (_, _, valid, hint) in FIELDS.items():
            if not valid(a[k]):
                ap.error(f"--{k} {a[k]!r} invalid, expected {hint}")

    bundle = get_model()
    row = pd.DataFrame([a])[bundle["columns"]]
    p = float(bundle["model"].predict_proba(row)[0, 1])
    thr = bundle["threshold"]
    verdict = "DISEASE LIKELY" if p > thr else "disease unlikely"

    print(f"\n  risk score        {p:.1%}")
    print(f"  threshold         {thr:.0%}  (tuned to catch {RECALL_TARGET:.0%} of sick patients)")
    print(f"  verdict           {verdict}")
    print(f"\n  Screening tool trained on 303 patients from a 1988 study.")
    print(f"  About 1 in 3 flagged patients turn out healthy, and it still")
    print(f"  misses about 1 in 10 who are sick. NOT a diagnosis - see a doctor.")


if __name__ == "__main__":
    main()
