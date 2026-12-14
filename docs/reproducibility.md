# Reproducibility notes

## Data

| Item | Value |
|---|---|
| Source | <https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset> |
| Downloaded | 2026-12-14 |
| File | `diabetes_prediction_dataset.csv` |
| SHA-256 | `f233fc470e904201f35310d061cb46ca0a6bc7ca5c3e428b769fb4f87f69929b` |
| Raw shape | 100,000 rows, 9 columns |

The file is not committed. The Kaggle page does not let a reader trace records back to a
clinical source, and several columns behave like coded or imputed values (HbA1c and glucose take
only a few distinct values, one BMI value is repeated many times). Treat it as a teaching and
method-development dataset.

## Procedure

1. Validate columns case-insensitively; targets must be 0/1.
2. Drop exact duplicate rows (the article states duplicates were deleted).
3. Split 60/20/20 into train, validation and test with seed 42. Rows with an identical feature
   vector stay in one partition. Splits are stratified on the label combination.
4. Fit preprocessing, grid search (5 grouped folds) and models on training rows only.
5. Select the model per disease by cross-validated average precision.
6. Fit calibrators and choose the F1-maximising threshold on validation rows.
7. Evaluate once on test rows.

## Commands

```bash
pip install -e ".[boost,explain,resample,dev]"
python scripts/download_data.py --yes      # explicit, optional
python scripts/run_eda.py         --config configs/default.yaml
python scripts/train_models.py    --config configs/default.yaml
python scripts/evaluate_models.py --config configs/default.yaml
python scripts/run_shap.py        --config configs/default.yaml
python scripts/build_report.py    --config configs/default.yaml
```

Each experiment writes `outputs/experiments/<name>/metadata.json` (parameters, seed, input hash,
split-manifest hash, thresholds, input columns) and `test_metrics.json`.

## Fitted models

`outputs/models/bundle.joblib` is a pickle and is not committed. Load only a bundle you produced
yourself: loading an untrusted pickle can run arbitrary code.

## Secret scan before publishing

```bash
gitleaks detect --source . --redact      # or: pre-commit install
git diff --cached                        # read what you are about to publish
```

## Publishing

Authenticate with the GitHub CLI (`gh auth login`) or a credential manager; never put a token in
a file, a remote URL or a command line.

```bash
git remote add origin https://github.com/<YOUR_USERNAME>/<REPOSITORY>.git
git push -u origin main
```

## Deviations from the article and the specification

- Iterative multi-label stratification (`iterative-stratification`) is not used; the grouped
  label-combination fallback in `splitting.py` is.
- The article reports an 80/20 split; here the 80% is divided into 60% training and 20%
  validation so that calibration and thresholds never touch test rows.
- SMOTE is a comparison experiment only. It works on one label at a time.
- The article's Tableau percentile charts are replaced by prevalence with intervals.
- `MultiOutputClassifier` fits the same independent estimators as one-vs-rest, so matching
  results are expected.
- `ClassifierChain` results depend on the label order (diabetes, hypertension, heart disease).
