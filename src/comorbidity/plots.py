"""Deterministic PNG figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from .io import output_dir  # noqa: E402
from .metrics import wilson_interval  # noqa: E402
from .pipeline import calibrated, predict_raw  # noqa: E402

SMOKING_ORDER = ["never", "not current", "former", "ever", "current", "No Info"]
GENDER_ORDER = ["Female", "Male", "Other"]


def save(cfg: dict, figure, name: str):
    path = output_dir(cfg, "figures") / f"{name}.png"
    figure.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)
    return path


def _ordered(values: pd.Series, order: list) -> list:
    present = list(values.unique())
    return [v for v in order if v in present] + sorted(v for v in present if v not in order)


def _prevalence_bar(cfg, frame, column, title, name, note=""):
    minimum = cfg["subgroup"]["min_group_size"]
    sizes = frame["gender"].value_counts()
    groups = [g for g in _ordered(frame["gender"], GENDER_ORDER) if sizes[g] >= minimum]
    hidden = [f"{g} (n={sizes[g]}, cases={int(frame.loc[frame.gender == g, column].sum())})"
              for g in _ordered(frame["gender"], GENDER_ORDER) if sizes[g] < minimum]
    if hidden:
        note += "\nNot drawn, too few records: " + ", ".join(hidden)
    rates, errors, labels = [], [[], []], []
    for group in groups:
        values = frame.loc[frame.gender == group, column]
        rate = values.mean()
        low, high = wilson_interval(int(values.sum()), len(values))
        rates.append(100 * rate)
        errors[0].append(100 * (rate - low))
        errors[1].append(100 * (high - rate))
        labels.append(f"{group}\n(n={len(values):,}; cases={int(values.sum()):,})")
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    axis.bar(labels, rates, yerr=errors, capsize=4, color="#4477aa")
    for i, rate in enumerate(rates):
        axis.annotate(f"{rate:.2f}%", (i, rate), xytext=(14, 4), textcoords="offset points")
    axis.set(title=title, ylabel="Prevalence (% of group), 95% Wilson interval", xlabel="Gender" + note)
    save(cfg, figure, name)


def eda_figures(cfg: dict, frame: pd.DataFrame) -> None:
    n = f"n={len(frame):,}"
    sets = [(0, "No diabetes", "#4477aa"), (1, "Diabetes", "#cc6677")]

    figure, axis = plt.subplots(figsize=(7, 4.2))
    for value, label, colour in sets:
        axis.hist(frame.loc[frame.diabetes == value, "age"], bins=range(0, 86, 5), density=True,
                  alpha=0.55, label=label, color=colour)
    axis.set(title=f"Age distribution by diabetes status ({n})", xlabel="Age (years)",
             ylabel="Density within status")
    axis.legend()
    save(cfg, figure, "fig01_age_diabetes")

    sample = frame.sample(min(len(frame), 8000), random_state=cfg["seed"])
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for value, label, colour in sets:
        part = sample[sample.diabetes == value]
        axis.scatter(part.bmi, part.HbA1c_level, s=6, alpha=0.35, color=colour, label=label)
    axis.set(title=f"BMI and HbA1c by diabetes status (random {len(sample):,} rows)",
             xlabel="BMI (kg/m²)", ylabel="HbA1c (%)")
    axis.legend(markerscale=2)
    save(cfg, figure, "fig02_bmi_hba1c_diabetes")

    targets = cfg["data"]["target_columns"]
    counts = frame[targets].sum(axis=1).value_counts().reindex(range(len(targets) + 1), fill_value=0)
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    axis.bar(counts.index.astype(str), counts.values, color="#4477aa")
    for i, value in enumerate(counts.values):
        axis.annotate(f"{value:,}\n({value / len(frame):.2%})", (i, value), ha="center", va="bottom")
    axis.set(title=f"Number of disease labels per record ({n})", xlabel="Labels present",
             ylabel="Records")
    axis.set_ylim(top=counts.max() * 1.15)
    save(cfg, figure, "fig03_disease_count")

    smoking = _ordered(frame.smoking_history, SMOKING_ORDER)
    table = frame.pivot_table("blood_glucose_level", "smoking_history", "diabetes").reindex(smoking)
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(smoking))
    for offset, (value, label, colour) in zip((-0.2, 0.2), sets, strict=True):
        axis.bar(x + offset, table[value], width=0.4, label=label, color=colour)
    axis.set_xticks(x, smoking)
    axis.set(title=f"Mean blood glucose by smoking history and diabetes status ({n})",
             xlabel="Smoking history", ylabel="Mean blood glucose (mg/dL)")
    axis.legend(loc="lower right")
    save(cfg, figure, "fig04_glucose_smoking_diabetes")

    _prevalence_bar(cfg, frame, "heart_disease", "Heart disease prevalence by gender",
                    "fig05_heart_disease_gender")
    _prevalence_bar(cfg, frame, "diabetes", "Diabetes prevalence by gender",
                    "fig06_diabetes_gender_variability",
                    "  (SD of the 0/1 label: " + ", ".join(
                        f"{g} {frame.loc[frame.gender == g, 'diabetes'].std():.2f}"
                        for g in ("Female", "Male") if (frame.gender == g).sum() > 1) + ")")
    _prevalence_bar(cfg, frame, "hypertension", "Hypertension prevalence by gender",
                    "fig07_hypertension_gender")

    grouped = frame.groupby("smoking_history").age.agg(["mean", "std", "count"]).reindex(smoking)
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    axis.errorbar(smoking, grouped["mean"], yerr=1.96 * grouped["std"] / np.sqrt(grouped["count"]),
                  marker="o", capsize=4, color="#4477aa")
    for i, value in enumerate(grouped["mean"]):
        axis.annotate(f"{value:.1f}", (i, value), xytext=(6, 6), textcoords="offset points")
    axis.set(title=f"Mean age by smoking history ({n})", xlabel="Smoking history",
             ylabel="Mean age (years), 95% interval")
    save(cfg, figure, "fig08_age_smoking")

    matrix = np.array([[int((frame[a] & frame[b]).sum()) for b in targets] for a in targets])
    lift = np.array([[(frame[a] & frame[b]).mean() / (frame[a].mean() * frame[b].mean())
                      for b in targets] for a in targets])
    shown = np.where(np.eye(len(targets), dtype=bool), np.nan, lift)
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1.4, 1])
    image = left.imshow(shown, cmap="Blues", vmin=1)
    left.set_xticks(range(len(targets)), targets, rotation=20)
    left.set_yticks(range(len(targets)), targets)
    for i in range(len(targets)):
        for j in range(len(targets)):
            extra = "" if i == j else f"\nlift {lift[i, j]:.2f}"
            left.text(j, i, f"{matrix[i, j]:,}{extra}", ha="center", va="center",
                      color="white" if i != j and lift[i, j] > 3 else "black")
    left.set_title("Co-occurring records and lift")
    figure.colorbar(image, ax=left, label="Lift over independence")
    right.bar(counts.index.astype(str), 100 * counts.values / len(frame), color="#4477aa")
    right.set(title="Labels per record", xlabel="Labels present", ylabel="% of records")
    figure.tight_layout()
    save(cfg, figure, "fig09_comorbidity_heatmap")


def roc_pr(cfg: dict, bundle: dict, test: pd.DataFrame) -> None:
    targets = cfg["data"]["target_columns"]
    figure, axes = plt.subplots(2, len(targets), figsize=(4.4 * len(targets), 8), squeeze=False)
    names = [n for n, s in bundle["experiments"].items() if n.startswith("tuned_")]
    for name in names:
        spec = bundle["experiments"][name]
        raw = predict_raw(spec, bundle["preprocessors"][spec["preprocessor"]], test)
        p = calibrated(spec, raw)
        for i, target in enumerate(targets):
            false, true, _ = roc_curve(test[target], p[:, i])
            precision, recall, _ = precision_recall_curve(test[target], p[:, i])
            label = name.replace("tuned_", "").replace("_", " ")
            axes[0, i].plot(false, true, label=label)
            axes[1, i].plot(recall, precision, label=label)
    for i, target in enumerate(targets):
        axes[0, i].plot([0, 1], [0, 1], "k--", linewidth=0.8)
        axes[0, i].set(title=f"ROC: {target}", xlabel="False positive rate", ylabel="True positive rate")
        axes[1, i].axhline(test[target].mean(), color="black", linestyle="--", linewidth=0.8,
                           label="prevalence")
        axes[1, i].set(title=f"Precision-recall: {target}", xlabel="Recall", ylabel="Precision")
        axes[0, i].legend(fontsize=8)
        axes[1, i].legend(fontsize=8)
    figure.suptitle(f"Tuned models on the held-out test rows (n={len(test):,})")
    figure.tight_layout()
    save(cfg, figure, "fig10_model_roc_pr")


def calibration(cfg: dict, reliability: pd.DataFrame) -> None:
    targets = cfg["data"]["target_columns"]
    figure, axes = plt.subplots(1, len(targets), figsize=(4.4 * len(targets), 4.2), squeeze=False)
    for axis, target in zip(axes[0], targets, strict=True):
        for variant, part in reliability[reliability.target == target].groupby("variant"):
            axis.plot(part.mean_predicted, part.observed_rate, marker="o", label=variant)
        axis.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="perfect")
        axis.set(title=f"Calibration: {target}", xlabel="Mean predicted probability",
                 ylabel="Observed rate")
        axis.legend(fontsize=8)
    figure.suptitle("Selected model per disease, test rows")
    figure.tight_layout()
    save(cfg, figure, "fig11_calibration")


def confusion_matrices(cfg: dict, rows: list[dict]) -> None:
    figure, axes = plt.subplots(1, len(rows), figsize=(4 * len(rows), 3.6), squeeze=False)
    for axis, row in zip(axes[0], rows, strict=True):
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        axis.imshow(matrix / matrix.sum(axis=1, keepdims=True).clip(min=1), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                share = matrix[i, j] / max(matrix[i].sum(), 1)
                axis.text(j, i, f"{matrix[i, j]:,}\n{share:.1%}", ha="center", va="center",
                          color="white" if share > 0.5 else "black")
        axis.set_xticks([0, 1], ["predicted no", "predicted yes"])
        axis.set_yticks([0, 1], ["actual no", "actual yes"])
        axis.set_title(f"{row['target']} (threshold {row['threshold']:.2f})")
    figure.tight_layout()
    save(cfg, figure, "confusion_matrices")
