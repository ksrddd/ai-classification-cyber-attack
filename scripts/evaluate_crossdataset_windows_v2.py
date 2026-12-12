"""Measure direct IDS estimates and fixed dataset-holdout Ridge predictions."""

from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_crossdataset_windows_v2 import BASE, DATASETS, METRICS, OUT
from scripts.run_f1_dataset_holdout import RIDGE_ALPHA, dataset_fold

ID = ["source", "target", "family", "window_id"]
DIRECT = ("baseline", "raw", "sigmoid", "bbse")
DRIFT = ("domain_auc", "mmd2", "atc", "mean_conf", "shap_rank_dist", "shap_top10_dist")


def metrics_for_estimates(truth: pd.Series, prediction: pd.Series) -> dict[str, int | float]:
    """Compute paired MAE and Spearman using rows with both values present."""
    valid = truth.notna() & prediction.notna()
    x, y = truth[valid], prediction[valid]
    paired = len(x)
    rho = spearmanr(x, y).statistic if paired > 1 and x.nunique() > 1 and y.nunique() > 1 else np.nan
    return {"n_total": len(truth), "n": paired, "mae": (x - y).abs().mean(), "spearman": rho}


def build_fold(fit: pd.DataFrame, test: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Predict with direct estimators and preregistered Ridge feature sets."""
    truth = f"true_{metric}"
    fit = fit.dropna(subset=[truth])
    core = [f"{name}_{metric}" for name in ("raw", "sigmoid", "bbse")] + ["pred_attack_rate"]
    broad = [*core, *DRIFT]
    methods = {f"ridge_single_{col}": [col] for col in broad}
    methods.update({"ridge_core": core, "ridge_broad": broad})
    estimators = {name: test[f"{name}_{metric}"].to_numpy() for name in DIRECT}
    if metric == "macro_f1":
        estimators.update({name: test[column].to_numpy() for name, column in (
            ("const05", "const05_macro_f1"), ("soft", "soft_macro_f1"),
            ("source_pooled_v1", "source_pooled_macro_f1"),
        )})
    output = []
    for estimator, prediction in estimators.items():
        output.append(test[ID].assign(metric=metric, estimator=estimator, truth=test[truth],
                                      prediction=prediction, n_fit=0, features="", standardize=False,
                                      clipped=False, bbse_prevalence_clipped=estimator == "bbse",
                                      held_out_dataset=test.target, fold_local_median_imputation=False))
    for name, features in methods.items():
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        model.fit(fit[features], fit[truth])
        prediction = np.clip(model.predict(test[features]), 0, 1)
        output.append(test[ID].assign(metric=metric, estimator=name, truth=test[truth],
                                      prediction=prediction, n_fit=len(fit), features="|".join(features),
                                      standardize=True, clipped=True, bbse_prevalence_clipped=False,
                                      held_out_dataset=test.target, fold_local_median_imputation=True))
    return pd.concat(output, ignore_index=True)


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    """Summarize every direction, target holdout, and pooled evaluation."""
    common = ["family", "metric", "estimator"]
    results = []
    for scope, groups in (
        ("direction", [*common, "source", "target"]),
        ("held_out_dataset", [*common, "target"]),
        ("pooled", common),
    ):
        for keys, part in preds.groupby(groups):
            results.append({"scope": scope, **dict(zip(groups, keys, strict=True)),
                            **metrics_for_estimates(part.truth, part.prediction)})
    return pd.DataFrame(results)


def main() -> None:
    """Write fold outputs, metrics, and plots for all requested endpoints."""
    frame = pd.read_csv(OUT / "window_predictions.csv", float_precision="round_trip")
    eligible = frame[frame.n_attack.gt(0) & frame.n_benign.gt(0)]
    assert eligible.groupby("family").size().to_dict() == {"legacy": 116, "mixed": 240}
    forecasts, fold_audit = [], []
    for family, part in eligible.groupby("family"):
        for held_out in DATASETS:
            fit, test = dataset_fold(part, held_out)
            assert set(fit.source).isdisjoint({held_out}) and set(fit.target).isdisjoint({held_out})
            assert test.target.eq(held_out).all()
            for (source, target), group in part.groupby(["source", "target"]):
                role = "test" if target == held_out else ("excluded" if source == held_out else "fit")
                fold_audit.append({"family": family, "held_out_dataset": held_out, "source": source,
                                   "target": target, "role": role, "n": len(group)})
            forecasts.extend(build_fold(fit, test, metric) for metric in METRICS)
    preds = pd.concat(forecasts, ignore_index=True)
    assert preds.prediction.dropna().between(0, 1).all()
    preds.to_csv(OUT / "dataset_holdout_predictions.csv", index=False)
    pd.DataFrame(fold_audit).to_csv(OUT / "dataset_holdout_folds.csv", index=False)
    summary = summarize(preds)
    summary.to_csv(OUT / "estimator_metrics.csv", index=False)

    legacy = pd.read_csv(BASE / "window_audit_v2/windows.csv")
    stats = []
    for family, selected in (("legacy_all", legacy),
                             ("legacy_mixed", legacy.query("n_attack > 0 and n_benign > 0"))):
        for estimator in ("est_const05", "est_raw", "est_sigmoid", "est_bbse", "est_ridge"):
            stats.append({"family": family, "estimator": estimator,
                          **metrics_for_estimates(selected.true_macro_f1, selected[estimator])})
    pd.DataFrame(stats).to_csv(OUT / "legacy_v1_reference_metrics.csv", index=False)

    for score, xlabel in (("mae", "Mean absolute error"), ("spearman", "Spearman rho")):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
        colors = ["#324f62", "#3f7192", "#27796a", "#9f6323", "#795586", "#ac4823"]
        order = ["baseline", "raw", "sigmoid", "bbse", "ridge_core", "ridge_broad"]
        for row, family in enumerate(("legacy", "mixed")):
            for col, metric in enumerate(METRICS):
                ax = axes[row, col]
                cell = summary.query("scope == 'pooled' and family == @family and metric == @metric")
                cell = cell.set_index("estimator").reindex(order)
                positions = np.arange(len(order))
                ax.barh(positions, cell[score], color=colors)
                ax.set(title=f"{('Original mixed only' if family == 'legacy' else 'Fixed prevalence')}\n"
                             f"{metric.replace('_', ' ')}", xlabel=xlabel,
                       yticks=positions, yticklabels=[item.replace("_", " ") for item in order] if col == 0 else [])
                ax.invert_yaxis()
                if score == "mae":
                    ax.set_xlim(0, 1)
                else:
                    ax.set_xlim(-1, 1)
                    ax.axvline(0, color="grey", linewidth=.8)
        fig.savefig(OUT / f"{score}_by_target.png", dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    main()
