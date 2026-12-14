"""SHAP explanations of the selected model for each disease (association, not causation)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import PipelineError  # noqa: E402
from .io import output_dir, write_table  # noqa: E402
from .pipeline import load_bundle  # noqa: E402
from .plots import save  # noqa: E402
from .preprocessing import feature_names, source_feature  # noqa: E402

WARNING = "SHAP describes what the model uses (association). It is not evidence of causation."


def shap_matrix(model, background: np.ndarray, rows: np.ndarray):
    """Return ``(values, base_value, method, scale)`` for the positive class."""
    import shap

    kind = type(model).__name__
    if kind == "LogisticRegression":
        explainer = shap.LinearExplainer(model, shap.maskers.Independent(background,
                                                                         max_samples=len(background)))
        values, method, scale = explainer.shap_values(rows), "LinearExplainer", "log-odds"
    else:
        try:
            explainer = shap.TreeExplainer(model, data=background,
                                           feature_perturbation="interventional")
            values = explainer.shap_values(rows, check_additivity=False)
            method = "TreeExplainer (interventional)"
            scale = "probability" if kind == "RandomForestClassifier" else "log-odds"
        except Exception as exc:  # shap raises several types for unsupported models
            explainer = shap.Explainer(lambda x: model.predict_proba(x)[:, 1], background)
            values = explainer(rows).values
            method, scale = f"model-agnostic fallback ({type(exc).__name__})", "probability"
    values = values[1] if isinstance(values, list) else np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    base = np.ravel(getattr(explainer, "expected_value", np.zeros(1)))[-1]
    return values, float(base), method, scale


def _finish(cfg: dict, name: str, title: str) -> None:
    figure = plt.gcf()
    figure.suptitle(title, fontsize=10)
    figure.text(0.01, -0.01, WARNING, fontsize=7)
    save(cfg, figure, name)


def run_shap(cfg: dict) -> pd.DataFrame:
    if not cfg["explainability"]["enabled"]:
        raise PipelineError("explainability.enabled is false in the configuration.")
    try:
        import shap
    except ImportError as exc:
        raise PipelineError("The 'shap' package is not installed (pip install shap).") from exc
    bundle, frame, parts = load_bundle(cfg)
    targets = cfg["data"]["target_columns"]
    categorical = cfg["data"]["categorical_columns"]
    rng = np.random.default_rng(cfg["seed"])
    settings = cfg["explainability"]

    def pick(index, size):
        return np.sort(rng.choice(index, size=min(size, len(index)), replace=False))

    background_index = pick(parts["train"], settings["background_size"])  # training rows only
    explain_index = pick(parts["test"], settings["explain_size"])
    rows, panels = [], []
    for i, target in enumerate(targets):
        spec = bundle["experiments"][bundle["selected"][target]]
        pre = bundle["preprocessors"][spec["preprocessor"]]
        inputs = list(pre.feature_names_in_)
        names = feature_names(pre)
        background = pre.transform(frame.iloc[background_index][inputs])
        matrix = pre.transform(frame.iloc[explain_index][inputs])
        model = spec["model"][i]
        values, base, method, scale = shap_matrix(model, background, matrix)
        if values.shape != (len(matrix), len(names)):
            raise PipelineError(f"SHAP output {values.shape} does not match {len(names)} features.")

        grouped: dict[str, np.ndarray] = {}
        for j, name in enumerate(names):
            column = source_feature(name, categorical)
            grouped[column] = grouped.get(column, 0) + values[:, j]
        importance = sorted(((c, float(np.abs(v).mean())) for c, v in grouped.items()),
                            key=lambda item: -item[1])
        total = sum(v for _, v in importance) or 1.0
        rows += [{"target": target, "model": bundle["selected"][target], "rank": rank,
                  "feature": column, "mean_abs_shap": value, "share": value / total,
                  "method": method, "scale": scale, "rows_explained": len(matrix),
                  "background_rows": len(background)}
                 for rank, (column, value) in enumerate(importance, 1)]
        panels.append((target, importance, scale))

        shown = pd.DataFrame(matrix, columns=names)
        title = f"{target}: {bundle['selected'][target]} ({scale})"
        for plot_type, suffix in (("bar", "bar"), ("dot", "beeswarm")):
            shap.summary_plot(values, shown, plot_type=plot_type, show=False, max_display=12,
                              rng=np.random.default_rng(cfg["seed"]))
            _finish(cfg, f"shap_{suffix}_{target}", title)
        top = names.index(importance[0][0]) if importance[0][0] in names else int(
            np.argmax(np.abs(values).mean(axis=0)))
        figure, axis = plt.subplots(figsize=(6.5, 4.2))
        original = frame.iloc[explain_index][inputs]
        x = original[names[top]] if names[top] in original else shown[names[top]]
        axis.scatter(x, values[:, top], s=6, alpha=0.4, color="#4477aa")
        axis.set(xlabel=names[top], ylabel=f"SHAP value ({scale})")
        _finish(cfg, f"shap_dependence_{target}", title)

        highest = int(np.argmax(values.sum(axis=1)))
        shap.plots.waterfall(shap.Explanation(values=values[highest], base_values=base,
                                              data=np.round(matrix[highest], 2),
                                              feature_names=names), show=False, max_display=10)
        _finish(cfg, f"shap_local_{target}", title + ": highest-scoring explained test row "
                "(inputs standardised)")

    figure, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.8), squeeze=False)
    for axis, (target, importance, scale) in zip(axes[0], panels, strict=True):
        axis.barh([c for c, _ in importance][::-1], [v for _, v in importance][::-1], color="#4477aa")
        axis.set(title=target, xlabel=f"Mean |SHAP| ({scale})")
    figure.tight_layout()
    figure.text(0.01, -0.02, WARNING + " Scales may differ between panels.", fontsize=8)
    save(cfg, figure, "fig12_shap_summary_by_target")
    table = pd.DataFrame(rows)
    write_table(cfg, table, "shap_importance_by_target")
    (output_dir(cfg) / "shap_warning.txt").write_text(WARNING + "\n", encoding="utf-8")
    return table
