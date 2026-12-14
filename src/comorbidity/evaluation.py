"""Final evaluation on the test partition. No model or threshold is chosen here."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import plots
from .calibration import reliability_table
from .io import output_dir, write_json, write_table
from .metrics import binary_metrics, bootstrap_interval, multilabel_metrics
from .pipeline import calibrated, load_bundle, predict_raw, selected_predictions
from .subgroup import subgroup_metrics


def evaluate(cfg: dict) -> pd.DataFrame:
    bundle, frame, parts = load_bundle(cfg)
    targets = cfg["data"]["target_columns"]
    test = frame.iloc[parts["test"]].reset_index(drop=True)
    y = test[targets].to_numpy()

    label_rows, multi_rows = [], []
    for name, spec in bundle["experiments"].items():
        raw = predict_raw(spec, bundle["preprocessors"][spec["preprocessor"]], test)
        p = calibrated(spec, raw) if spec["method"] != "none" else raw
        metrics = {}
        for i, target in enumerate(targets):
            row = binary_metrics(y[:, i], p[:, i], spec["thresholds"][i])
            at_half = binary_metrics(y[:, i], p[:, i], 0.5)
            row.update({f"{k}_at_0.5": at_half[k] for k in ("precision", "recall", "specificity")})
            metrics[target] = row
            label_rows.append({"experiment": name, "role": spec["role"], "target": target,
                               "selected": bundle["selected"][target] == name, **row})
        multi = multilabel_metrics(y, p, spec["thresholds"])
        multi_rows.append({"experiment": name, "role": spec["role"], **multi})
        write_json(output_dir(cfg, "experiments", name) / "test_metrics.json",
                   {"per_label": metrics, "multilabel": multi})

    p_selected, thresholds = selected_predictions(bundle, test, targets)
    multi_rows.insert(0, {"experiment": "selected_per_label", "role": "final",
                          **multilabel_metrics(y, p_selected, thresholds)})
    per_label = pd.DataFrame(label_rows)
    write_table(cfg, per_label, "test_metrics_per_label")
    write_table(cfg, pd.DataFrame(multi_rows), "multilabel_metrics")

    final_rows, confusion_rows, reliability, calibration_rows = [], [], [], []
    for i, target in enumerate(targets):
        name = bundle["selected"][target]
        spec = bundle["experiments"][name]
        row = binary_metrics(y[:, i], p_selected[:, i], thresholds[i])
        for metric_name, metric in (("auroc", roc_auc_score), ("average_precision",
                                                              average_precision_score)):
            low, high = bootstrap_interval(y[:, i], p_selected[:, i], metric,
                                           cfg["subgroup"]["bootstrap"], cfg["seed"])
            row[f"{metric_name}_ci_low"], row[f"{metric_name}_ci_high"] = low, high
        final_rows.append({"target": target, "model": name, **row})
        confusion_rows.append({"target": target, "model": name, "threshold": thresholds[i],
                               **{k: row[k] for k in ("tn", "fp", "fn", "tp")}})
        raw = predict_raw(spec, bundle["preprocessors"][spec["preprocessor"]], test)
        variants = {"uncalibrated": raw[:, i],
                    "sigmoid": calibrated(spec, raw, "sigmoid")[:, i],
                    "isotonic": calibrated(spec, raw, "isotonic")[:, i]}
        for variant, p in variants.items():
            m = binary_metrics(y[:, i], p)
            calibration_rows.append({"target": target, "model": name, "variant": variant,
                                     "used_in_final": variant == spec["method"],
                                     "brier": m["brier"], "ece": m["ece"],
                                     "mean_predicted": float(p.mean()),
                                     "observed_prevalence": m["prevalence"]})
            table = reliability_table(y[:, i], p)
            reliability.append(table.assign(target=target, variant=variant))
    write_table(cfg, pd.DataFrame(final_rows), "final_test_metrics")
    write_table(cfg, pd.DataFrame(confusion_rows), "confusion_matrices")
    write_table(cfg, pd.DataFrame(calibration_rows), "calibration_metrics")
    reliability_frame = pd.concat(reliability, ignore_index=True)
    write_table(cfg, reliability_frame, "reliability_curves")
    write_table(cfg, subgroup_metrics(test, y, p_selected, thresholds, cfg), "subgroup_metrics")

    plots.roc_pr(cfg, bundle, test)
    plots.calibration(cfg, reliability_frame)
    plots.confusion_matrices(cfg, confusion_rows)
    np.savez_compressed(output_dir(cfg, "models") / "test_predictions.npz", y=y, p=p_selected)
    return pd.DataFrame(final_rows)
