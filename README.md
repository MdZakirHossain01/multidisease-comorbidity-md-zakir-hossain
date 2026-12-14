# Multi-disease comorbidity association framework

Diabetes, hypertension and heart disease modelled together from six demographic, behavioural and
clinical variables, with calibrated probabilities, subgroup diagnostics and SHAP explanations.

This repository implements the method described in:

> Hossain MZ, Khan MM, Islam R, Nahar K, Kabir MF. *Formulation of a Multi-Disease Comorbidity
> Prediction Framework: A Data-Driven Case Analysis on Diabetes, Hypertension, and Cardiovascular
> Risk Trajectories.* Journal of Computer Science and Technology Studies, 2023, 5(3), 161–182.
> <https://doi.org/10.32996/jcsts.2023.5.3.12>

> [!IMPORTANT]
> The data are cross-sectional. Everything here is **co-occurrence association**, not prediction of
> future disease and not a causal or longitudinal result. It is research code, not a medical
> device, and must not be used for diagnosis or treatment decisions.

## Results (recomputed, held-out test rows, n = 19,230)

| Disease | Selected model | Prevalence | AUROC | Average precision | Precision | Recall | Specificity | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Diabetes | XGBoost | 8.8% | 0.978 | 0.882 | 0.977 | 0.672 | 0.999 | 0.024 |
| Hypertension | XGBoost | 7.8% | 0.813 | 0.221 | 0.224 | 0.478 | 0.861 | 0.065 |
| Heart disease | Logistic regression | 4.1% | 0.875 | 0.192 | 0.197 | 0.438 | 0.924 | 0.036 |

The article reports **no classification metrics**, so these numbers have nothing published to be
compared with. Full tables: [`outputs/RESULTS.md`](outputs/RESULTS.md).

### Read these before quoting a number

- **The diabetes score is largely definitional.** In this file every record with HbA1c ≥ 7.0 is
  diabetic and none with HbA1c < 5.7 is. Removing HbA1c and glucose drops diabetes average
  precision from 0.88 to 0.31 (`no_glycaemic_*` experiments).
- **Hypertension and heart disease are hard to identify from these inputs.** AUROC looks good but
  average precision is about 0.2: roughly four of every five flagged records are false alarms.
- **Exact-match accuracy is below a do-nothing baseline.** Predicting "no disease" for everyone is
  exactly right for 83.4% of test rows; the selected models get 77.6%, because thresholds are set
  to maximise per-disease F1, which trades false alarms for recall.
- **The data look processed.** HbA1c and glucose take only 18 distinct values each, 25,495 rows
  share one BMI value (27.32), smoking history is "No Info" for 35,816 rows, and the Kaggle page
  does not allow tracing records to a clinical source.

![Label co-occurrence](outputs/figures/fig09_comorbidity_heatmap.png)

![SHAP importance by disease](outputs/figures/fig12_shap_summary_by_target.png)

## Comparison with the article

Details in [`outputs/tables/paper_vs_recomputed.md`](outputs/tables/paper_vs_recomputed.md).

| Article | Recomputed from the Kaggle file |
|---|---|
| Heart disease: male nearly 100%, female 50% (Fig. 5) | Prevalence is 5.9% male, 2.8% female. The article's chart appears to show percentile ranks, not prevalence. |
| Hypertension: female almost 100%, male nearly 50% (Fig. 7) | 7.4% female, 8.2% male: the order is reversed. |
| A large proportion have all three conditions (§4.3) | 358 of 96,146 records (0.37%). |
| Linear regression on 49 observations, R² 0.456 (Fig. 9) | On 96,146 records R² is 0.353, and the heart disease and BMI coefficients change sign. |
| Gender SD of diabetes about 0.30 male, 0.27 female (Fig. 6) | Matches (0.301, 0.270). It reflects prevalence, not glycaemic variability. |

## Install

Python 3.11 or newer.

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[boost,explain,resample,dev]"
```

`boost`, `explain` and `resample` are optional. Without XGBoost the pipeline uses
`HistGradientBoostingClassifier` under the same experiment names (recorded in
`outputs/models/model_metadata.json`); without imbalanced-learn, random oversampling replaces
SMOTE. `requirements.txt` lists the versions behind the committed results.

## Data

The data are not in this repository. Download
[the Kaggle Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)
and place `diabetes_prediction_dataset.csv` in `data/raw/`, or run:

```bash
python scripts/download_data.py --yes
```

Nothing downloads automatically. The pipeline records the file's SHA-256 and compares it with the
one used here (`f233fc47…29929b`).

| Column | Role | Meaning |
|---|---|---|
| `gender` | input | Female, Male, Other |
| `age` | input | years |
| `smoking_history` | input | never, No Info, former, current, not current, ever |
| `bmi` | input | kg/m² |
| `HbA1c_level` | input | % |
| `blood_glucose_level` | input | mg/dL |
| `diabetes` | **target** | 0/1 |
| `hypertension` | **target** | 0/1 |
| `heart_disease` | **target** | 0/1 |

## Run

```bash
python scripts/run_eda.py         --config configs/default.yaml
python scripts/train_models.py    --config configs/default.yaml   # about 20 min on the test machine
python scripts/evaluate_models.py --config configs/default.yaml
python scripts/run_shap.py        --config configs/default.yaml
python scripts/build_report.py    --config configs/default.yaml
python -m pytest -q
ruff check .
```

## Method

**Targets and leakage policy.** No disease label is an input to any valid experiment, and the
configuration loader refuses one. The decision for every column is written to
`outputs/tables/leakage_audit.csv`. The one exception is `leakage_demo_logistic_regression`, which
feeds the other two labels in on purpose, is named as invalid and is never eligible for selection.

**Preprocessing.** Exact duplicate rows are removed. Numeric inputs: median imputation and
standardisation. Categorical inputs: most-frequent imputation and one-hot encoding. Everything is
fitted on training rows (inside each fold during cross-validation).

**Splitting.** 60% train, 20% validation, 20% test, seed 42, stratified on the label combination.
Identical feature vectors never cross partitions.

**Models.** One binary logistic regression, random forest and XGBoost per disease (default and
grid-searched); `MultiOutputClassifier` and `ClassifierChain` comparisons; unweighted and SMOTE
variants; a no-glycaemic-inputs ablation. Class weighting is used in the main models.

**Validation.** 5-fold grouped cross-validation on training rows selects parameters and the model
per disease (average precision). Sigmoid calibration and F1-maximising thresholds are fitted on
validation rows. Test rows are used only for the final report.

**Metrics.** Per disease: AUROC, average precision, precision, recall, specificity, F1, balanced
accuracy, Brier score, expected calibration error (10 equal-width bins), confusion matrix. Across
diseases: Hamming loss, exact match, Jaccard, label-ranking average precision (LRAP counts a row
with no disease as perfect, so it is also reported for rows with at least one). Undefined values
are left blank with the reason.

**SHAP.** Computed for the selected model of each disease with training rows as background and
2,000 test rows explained, in log-odds of the uncalibrated model. It shows what the model uses,
not what causes disease.

**Subgroups.** By gender, age band and smoking history, with counts and intervals; groups under 100
records or 10 positives are flagged and their performance metrics withheld.

## Outputs

| Path | Content |
|---|---|
| `outputs/RESULTS.md` | summary of all experiments |
| `outputs/tables/` | every table as CSV and Markdown |
| `outputs/figures/` | figures 1–12, confusion matrices, per-disease SHAP plots |
| `outputs/figure_manifest.csv` | figure captions |
| `outputs/experiments/<name>/` | parameters, seed, hashes, thresholds, test metrics |
| `outputs/models/` | fitted models (created locally, not committed) |

```text
configs/   default.yaml
src/comorbidity/   config, io, schema, preprocessing, splitting, models, tuning, metrics,
                   calibration, pipeline, evaluation, explainability, subgroup, eda, plots, report
scripts/   download_data, run_eda, train_models, evaluate_models, run_shap, build_report
tests/     unit tests and a synthetic end-to-end run (no real data needed)
notebooks/ 01_eda, 02_modeling
docs/      reproducibility.md
```

## Limitations

The source data are cross-sectional and anonymized. The implementation estimates statistical
associations and label co-occurrence in the supplied sample; it does not establish causality,
longitudinal progression, clinical utility, or medical diagnosis. External validation is required
before any real-world use.

Also: one public dataset of unclear clinical origin; only six inputs; diabetes is partly defined by
two of them; "Other" gender has 18 records; no cardiovascular risk trajectory can be modelled
without follow-up.

## Attribution

The article is the joint work of its five authors. This repository implementation — the
multi-disease comorbidity framework code, preprocessing and feature-engineering pipeline, model
training, validation, multi-label evaluation, SHAP analysis, visualization, testing and
documentation — is by **Md Zakir Hossain**, who maintains it, with AI assistance.

## Licence and citation

Code: [MIT](LICENSE). The article and dataset keep their own terms. See
[`CITATION.cff`](CITATION.cff).
