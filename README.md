# Heart Disease Risk Classifier

Predicts the probability that a patient has heart disease from 13 routine
clinical measurements. Calibrated logistic regression, scikit-learn only —
no GPU, trains in seconds.

**Data:** UCI Cleveland Heart Disease (303 patients, 83 with disease), fetched
from Hugging Face: [`datasets/buio/heart-disease`](https://huggingface.co/datasets/buio/heart-disease).
A copy is checked in as `heart.csv`; the scripts fall back to the HF URL if no
file is passed.

## Results

Nested 5-fold x 5-repeat CV (25 held-out folds, `C` tuned inside each outer
train split, so no leakage):

| | Brier ↓ | Log loss ↓ | ROC-AUC | Avg precision |
|---|---|---|---|---|
| uncalibrated | 0.1527 | 0.4694 | 0.9151 | 0.7715 |
| **sigmoid (Platt)** | 0.1059 | **0.3359** | 0.9151 | 0.7719 |
| isotonic | **0.1046** | 0.4170 | 0.9155 | 0.7685 |

**Calibration matters more than the model.** Both methods beat the raw model in
24 of 25 folds (Wilcoxon p < 0.0001). Uncalibrated, the tuned model squashes
every probability between 0.15 and 0.35, so a default 0.50 cutoff classifies
*every* patient as healthy despite ranking them well.

**Sigmoid vs isotonic is a coin flip on Brier** (p = 0.19) — but sigmoid wins
clearly on log loss (0.336 vs 0.417), because isotonic maps some patients to
exactly 0 or 1 and is badly wrong when it's wrong. Default to sigmoid.

![report](heart_report_sigmoid.png)

## Run it in Google Colab

`heart_disease_colab.ipynb` is the whole project in one notebook — it pulls the
data from Hugging Face, so there is nothing to upload and nothing to install.

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. **File → Upload notebook** → pick `heart_disease_colab.ipynb`
3. **Runtime → Run all** (~10 seconds, CPU runtime is fine)
4. Use the sliders and dropdowns in the *Predict for one patient* cell — the
   prediction re-runs as you change them

To open it straight from this repo instead (**File → Open notebook → GitHub**),
authorise Colab for private repos first, since this repo is private.

## Predict for one patient (local)

```bash
python3 predict.py                        # prompts for each of the 13 fields
python3 predict.py --age 63 --sex 1 ...   # or pass all 13 as flags
```

```
  risk score        68.7%
  threshold         24%  (tuned to catch 90% of sick patients)
  verdict           DISEASE LIKELY
```

First run trains and caches `model.pkl` (~5s); later runs load it instantly.
Delete that file to retrain. Each field is range-checked, and the interactive
mode re-asks on a bad entry.

## Usage

```bash
pip install -r requirements.txt

python3 predict.py                         # predict for one patient
python3 heart_ml.py heart.csv              # baseline: logistic regression vs random forest
python3 tune_plots.py heart.csv sigmoid    # tune + calibrate + write heart_report.png
python3 compare_cv.py heart.csv            # nested CV comparison of the three methods (~20s)
```

`tune_plots.py` takes an optional second argument (`sigmoid` or `isotonic`) to
force the calibration method; omitted, it picks by out-of-fold Brier.

## Choosing the decision threshold

The default 0.50 cutoff is not the right one for screening. `tune_plots.py`
picks the strictest threshold that still catches `RECALL_TARGET` (default 0.90)
of sick patients, measured out-of-fold on the training split only. On one
holdout that landed at 0.29: 76% recall, 62% precision, 5 of 21 sick patients
missed. Edit `RECALL_TARGET` at the top of the file to shift the trade-off.

## Files

| File | Purpose |
|---|---|
| `heart.csv` | the dataset, 303 rows |
| `heart_disease_colab.ipynb` | **the whole project as one Colab notebook** |
| `predict.py` | predict for a single patient locally (prompts or flags) |
| `heart_ml.py` | baseline models |
| `tune_plots.py` | hyperparameter + calibration + threshold tuning, 6-panel report |
| `compare_cv.py` | nested repeated CV comparing calibration methods |
| `heart_report_sigmoid.png` / `heart_report_isotonic.png` | generated reports |

## Caveats

This is a **1988 research dataset of 303 patients** and nothing here is
clinically valid. Known limits:

- The threshold was selected on one split; its recall target is not verified
  out-of-sample.
- The tuned `C` varied across folds (median 0.0028, 5 distinct values over 25
  folds) — it is not a stable value.
- `predict.py` trains on all 303 rows, so its own threshold is picked
  out-of-fold but its reported accuracy comes from the tables above, not from
  a fresh holdout.
- Calibration is fitted on ~240 rows; treat the probabilities as well-ordered
  risk scores, not as trustworthy absolute percentages.

Not for diagnosis, screening, or any decision about a real person.
