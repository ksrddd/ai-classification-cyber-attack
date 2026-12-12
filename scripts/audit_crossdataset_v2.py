"""Audit saved cross-dataset window results without fitting models."""

from pathlib import Path
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_f1_estimator_comparison import expected_macro_f1

BASE = ROOT / "results/crossdataset"
OUT = BASE / "window_audit_v2"
KEY = ["source", "target", "capture", "window"]
SIGNALS = {
    "domain_auc": "domain_auc", "mmd_squared": "mmd2", "mean_confidence": "mean_conf",
    "atc": "atc", "shap_rank_distance": "shap_rank_dist",
    "shap_top_k_distance": "shap_top10_dist",
}


def reconstruct(row: pd.Series) -> dict[str, float]:
    """Invert fixed-label F1 given exact true and predicted marginal counts."""
    n, a, b = row["n"], row["n_attack"], row["n_benign"]
    predicted = round(n * row["predicted_attack_rate"])
    assert np.isclose(predicted / n, row["predicted_attack_rate"], atol=1e-12, rtol=0)
    matches = []
    for tp in range(max(0, predicted - b), min(predicted, a) + 1):
        fp, fn, tn = predicted - tp, a - tp, b - predicted + tp
        if np.isclose(expected_macro_f1(tp, fp, fn, tn), row["macro_f1"], atol=1e-12, rtol=0):
            matches.append((tp, fp, tn))
    if len(matches) != 1:
        raise ValueError(f"Expected one confusion matrix for {row[KEY].to_dict()}: {matches}")
    tp, fp, tn = matches[0]
    return {
        "attack_recall": tp / a if a else np.nan, "benign_recall": tn / b if b else np.nan,
        "fpr": fp / b if b else np.nan, "balanced_accuracy": (tp / a + tn / b) / 2 if a and b else np.nan,
    }


def forest_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read checkpoint seeds and compare exact recall and SHAP ranks."""
    path = BASE / "class_drift_all_models_v1"
    drift = pd.read_csv(path / "class_drift.csv")
    frame = drift.query("model == 'random_forest' and source == 'ids2017'").copy()
    frame["recall_rank"] = frame.groupby("seed").transfer_recall.rank()
    frame["shap_rank"] = frame.groupby("seed").shap_spearman.rank()
    rows = []
    for seed, part in frame.groupby("seed"):
        record = {"seed": seed, "rho": spearmanr(part.shap_spearman, part.transfer_recall).statistic,
                  "n_zero_recall": part.transfer_recall.eq(0).sum(),
                  "n_distinct_recall_ranks": part.recall_rank.nunique()}
        for name in ("ids2017", "ids2018"):
            artifact = path / "checkpoints" / f"random_forest_{seed}" / f"{name}.joblib"
            model = joblib.load(artifact)
            record[f"{name}_random_state"] = model.random_state
            record[f"{name}_first_tree_state"] = model.estimators_[0].random_state
            del model
        rows.append(record)
    return frame, pd.DataFrame(rows)


def main() -> None:
    """Build the 160-row audit, plots, and RF diagnostics."""
    OUT.mkdir(parents=True, exist_ok=True)
    legacy = pd.read_csv(BASE / "f1_dataset_holdout_v1/windows.csv", float_precision="round_trip")
    assert len(legacy) == 160 and not legacy.duplicated(KEY).any()
    metrics = legacy.apply(reconstruct, axis=1, result_type="expand")
    scores = legacy.join(metrics)
    signal_frames = [
        pd.read_csv(BASE / name / file)
        for name, file in (("explanation_drift_pilot_v1", "pilot_windows.csv"), ("unsw_holdout_v1", "windows.csv"))
    ]
    signals = pd.concat(signal_frames)[KEY + list(SIGNALS)].rename(columns=SIGNALS)
    scores = scores.merge(signals, on=KEY, how="left", validate="one_to_one")
    scores["window_id"] = scores["capture"] + "#" + scores["window"].astype(str)
    scores["attack_prevalence"] = scores["n_attack"] / scores["n"]
    scores = scores.rename(columns={
        "n": "n_flows", "macro_f1": "true_macro_f1", "predicted_attack_rate": "pred_attack_rate",
        "constant_0_5": "est_const05", "raw_probabilities": "est_raw",
        "sigmoid_calibration": "est_sigmoid", "bbse": "est_bbse", "ridge": "est_ridge",
    })
    cols = ["source", "target", "window_id", "n_flows", "n_attack", "n_benign", "attack_prevalence",
            "true_macro_f1", "attack_recall", "benign_recall", "fpr", "balanced_accuracy", "pred_attack_rate",
            "est_const05", "est_raw", "est_sigmoid", "est_bbse", "est_ridge", *SIGNALS.values()]
    scores[cols].to_csv(OUT / "windows.csv", index=False)
    unique = scores.drop_duplicates(["target", "window_id"])
    counts = []
    for target, subset in unique.groupby("target"):
        p = subset.attack_prevalence
        counts.append({"target": target, "windows": len(p), "all_benign": p.eq(0).sum(),
                       "all_attack": p.eq(1).sum(), "single_class": p.isin([0, 1]).sum(),
                       "below_5_pct": p.lt(.05).sum(), "above_95_pct": p.gt(.95).sum()})
    pd.DataFrame(counts).to_csv(OUT / "prevalence_counts.csv", index=False)
    for col, data, label in (
        ("attack_prevalence", unique, "Unique target windows"),
        ("true_macro_f1", scores, "Directed evaluations"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharex=True, layout="constrained")
        for ax, (target, subset) in zip(axes, data.groupby("target"), strict=True):
            ax.hist(subset[col], bins=np.linspace(0, 1, 21), color="#275d88", edgecolor="white")
            ax.set(title=f"{target} (n={len(subset)})", xlabel=col.replace("_", " "), xlim=(0, 1))
        axes[0].set_ylabel(label)
        fig.savefig(OUT / f"{col}.png", dpi=160)
        plt.close(fig)
    details, checkpoints = forest_audit()
    details.to_csv(OUT / "rf_rank_details.csv", index=False)
    checkpoints.to_csv(OUT / "rf_checkpoint_seeds.csv", index=False)


if __name__ == "__main__":
    main()
