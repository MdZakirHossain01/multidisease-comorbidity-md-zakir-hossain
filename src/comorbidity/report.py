"""Model configuration table, comparison with the article, figure manifest and summary."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import PipelineError
from .io import load_dataset, markdown_table, output_dir, write_table
from .pipeline import load_bundle
from .schema import clean

# Values printed in the article (J. Comput. Sci. Technol. Stud. 5(3), 161-182).
PAPER_OLS = {"intercept": -0.8601285, "age": 0.00171084, "hypertension": 0.12174986,
             "heart_disease": -0.0808258, "bmi": -0.0083051, "HbA1c_level": 0.12104573,
             "blood_glucose_level": 0.00301969}
PAPER_OLS_STATS = {"observations": 49, "r_squared": 0.4556}

CAPTIONS = {
    "fig01_age_diabetes": "Age distribution within each diabetes status.",
    "fig02_bmi_hba1c_diabetes": "BMI against HbA1c, coloured by diabetes status (random sample).",
    "fig03_disease_count": "Number of the three disease labels carried by each record.",
    "fig04_glucose_smoking_diabetes": "Mean blood glucose by smoking history and diabetes status.",
    "fig05_heart_disease_gender": "Heart disease prevalence by gender with 95% intervals.",
    "fig06_diabetes_gender_variability": "Diabetes prevalence by gender; SD of the label in the axis note.",
    "fig07_hypertension_gender": "Hypertension prevalence by gender with 95% intervals.",
    "fig08_age_smoking": "Mean age by smoking history category.",
    "fig09_comorbidity_heatmap": "Label co-occurrence counts, lift and labels per record.",
    "fig10_model_roc_pr": "ROC and precision-recall curves of the tuned models on test rows.",
    "fig11_calibration": "Reliability curves of the selected models before and after calibration.",
    "fig12_shap_summary_by_target": "Mean absolute SHAP value per source feature and disease.",
    "confusion_matrices": "Test confusion matrices at validation-selected thresholds.",
}
for _target in ("diabetes", "hypertension", "heart_disease"):
    CAPTIONS.update({
        f"shap_bar_{_target}": f"Global SHAP importance of encoded features, {_target}.",
        f"shap_beeswarm_{_target}": f"SHAP value distribution of encoded features, {_target}.",
        f"shap_dependence_{_target}": f"SHAP dependence of the leading feature, {_target}.",
        f"shap_local_{_target}": f"Local SHAP explanation of one test record, {_target}.",
    })


def fit_ols(frame: pd.DataFrame) -> tuple[dict, float]:
    """The article's linear regression of diabetes, which uses two disease labels as inputs."""
    names = [k for k in PAPER_OLS if k != "intercept"]
    design = np.column_stack([np.ones(len(frame))] + [frame[n].to_numpy(float) for n in names])
    target = frame["diabetes"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ beta
    r2 = 1 - float(residual @ residual) / float(((target - target.mean()) ** 2).sum())
    return dict(zip(["intercept", *names], map(float, beta), strict=True)), r2


def paper_comparison(frame: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(item, paper, value, status, note):
        rows.append({"item": item, "article": paper, "recomputed": value, "status": status, "note": note})

    by_gender = {g: frame[frame.gender == g] for g in ("Female", "Male")}

    def rates(column):
        return ", ".join(f"{g} {100 * s[column].mean():.2f}%" for g, s in by_gender.items())

    add("Duplicate rows removed", "stated, no count", f"{len(raw) - len(frame):,} of {len(raw):,}",
        "recomputed", "Exact duplicate rows of the Kaggle file.")
    add("Fig 5: heart disease by gender", "male nearly 100%, female 50%", rates("heart_disease"),
        "not directly comparable",
        "The article's chart appears to be a percentile rank, not the share of patients with the disease.")
    add("Fig 7: hypertension by gender", "female almost 100%, male nearly 50%", rates("hypertension"),
        "not directly comparable",
        "The article describes a percentile rate. Recomputed values are prevalence.")
    add("Fig 6: SD of diabetes label by gender", "male ~0.30, female ~0.27",
        ", ".join(f"{g} {s.diabetes.std():.3f}" for g, s in by_gender.items()), "recomputed",
        "For a 0/1 label the SD is determined by prevalence; it does not measure glycaemic control.")
    targets = ["diabetes", "hypertension", "heart_disease"]
    count = frame[targets].sum(axis=1)
    add("Records with all three conditions", "large proportion (section 4.3)",
        f"{int((count == 3).sum()):,} ({100 * (count == 3).mean():.2f}%)", "recomputed",
        "Records with no label: " f"{100 * (count == 0).mean():.2f}%.")
    add("Fig 8: highest mean age by smoking group", "former smokers, about 60",
        f"{frame.groupby('smoking_history').age.mean().idxmax()} "
        f"{frame.groupby('smoking_history').age.mean().max():.1f}", "recomputed", "")
    coefficients, r2 = fit_ols(frame)
    add("Fig 9: regression observations", str(PAPER_OLS_STATS["observations"]), f"{len(frame):,}",
        "not directly comparable", "The article's 49 observations cannot be reconstructed.")
    add("Fig 9: R squared", f"{PAPER_OLS_STATS['r_squared']}", f"{r2:.4f}",
        "not directly comparable", "Full-data ordinary least squares on the same columns.")
    for name, value in PAPER_OLS.items():
        add(f"Fig 9: coefficient {name}", f"{value:.6g}", f"{coefficients[name]:.6g}",
            "not directly comparable",
            "Uses disease labels as inputs; reproduced for comparison only (leakage).")
    add("Classification metrics (LR, RF, XGBoost)", "none reported", "see final_test_metrics",
        "not available", "There is no published number to compare the model results with.")
    add("SHAP importance", "method named, no output shown", "see shap_importance_by_target",
        "not available", "")
    return pd.DataFrame(rows)


def build_report(cfg: dict) -> None:
    bundle, _, _ = load_bundle(cfg)
    tables = output_dir(cfg, "tables")
    needed = ["final_test_metrics", "multilabel_metrics", "test_metrics_per_label", "calibration_metrics"]
    absent = [n for n in needed if not (tables / f"{n}.csv").is_file()]
    if absent:
        raise PipelineError(f"Run scripts/evaluate_models.py first; missing: {', '.join(absent)}")

    targets = cfg["data"]["target_columns"]
    configurations = []
    for name, spec in bundle["experiments"].items():
        for i, target in enumerate(targets):
            model = spec["model"]
            estimator = model[i] if isinstance(model, list) else model.estimator
            configurations.append({
                "experiment": name, "role": spec["role"], "target": target,
                "estimator": type(estimator).__name__,
                "wrapper": "" if isinstance(model, list) else type(model).__name__,
                "selected_parameters": json.dumps(spec["params"][i], sort_keys=True),
                "calibration": spec["method"], "threshold": spec["thresholds"][i],
                "seed": cfg["seed"], "selected": bundle["selected"][target] == name})
    write_table(cfg, pd.DataFrame(configurations), "model_configurations")

    raw, _ = load_dataset(cfg)
    write_table(cfg, paper_comparison(clean(raw, cfg), raw), "paper_vs_recomputed")

    figures = output_dir(cfg, "figures")
    manifest = [{"figure": f"{p.stem}.png", "caption": CAPTIONS.get(p.stem, p.stem)}
                for p in sorted(figures.glob("*.png"))]
    pd.DataFrame(manifest).to_csv(output_dir(cfg) / "figure_manifest.csv", index=False,
                                  lineterminator="\n")

    final = pd.read_csv(tables / "final_test_metrics.csv")
    multi = pd.read_csv(tables / "multilabel_metrics.csv")
    per_label = pd.read_csv(tables / "test_metrics_per_label.csv")
    columns = ["target", "model", "prevalence", "auroc", "average_precision", "precision", "recall",
               "specificity", "f1", "balanced_accuracy", "brier", "ece", "threshold"]
    comparison = per_label.pivot(index="experiment", columns="target", values="average_precision")
    comparison = comparison.reset_index()
    environment = ", ".join(f"{k} {v}" for k, v in bundle["environment"].items())
    text = [
        "# Recomputed results", "",
        "Generated by `scripts/build_report.py`. All values are recomputed from the Kaggle file; "
        "none is a number published in the article, which reports no classification metrics.", "",
        f"- Input SHA-256: `{bundle['input_sha256']}`",
        f"- Split manifest SHA-256: `{bundle['split_manifest_sha256']}`",
        f"- Environment: {environment}", "",
        "## Selected model per disease (test rows)", "",
        "Selection used training cross-validation; calibration and thresholds used validation rows.", "",
        markdown_table(final[columns]),
        "## Multi-label metrics (test rows)", "", markdown_table(multi),
        "## Average precision of every experiment", "",
        "`leakage_demo_*` uses disease labels as inputs and is **not a valid model**.", "",
        markdown_table(comparison),
        "These are cross-sectional associations, not predictions of future disease, and must not be "
        "used for diagnosis or treatment.", "",
    ]
    (output_dir(cfg) / "RESULTS.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print(f"Report written to {output_dir(cfg) / 'RESULTS.md'}")
