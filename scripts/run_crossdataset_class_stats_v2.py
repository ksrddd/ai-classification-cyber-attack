"""Test the archived class-level SHAP and transfer-recall correlations."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config.constants import RANDOM_STATE

BASE = ROOT / "results/crossdataset"
OUT = BASE / "class_drift_inference_v2"
SHUFFLES = 10_000
BOOTSTRAPS = 10_000
SIGNALS = ("shap_spearman", "shap_top_10_jaccard")
STRATUM = ["model", "seed", "source", "target"]


def correlation(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute rowwise weighted Pearson correlations with undefined cases as NaN."""
    mass = weights.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = x - (x * weights).sum(axis=1, keepdims=True) / mass
        y = y - (y * weights).sum(axis=1, keepdims=True) / mass
        norm = np.sqrt((x * x * weights).sum(axis=1) * (y * y * weights).sum(axis=1))
        return (x * y * weights).sum(axis=1) / norm


def weighted_midranks(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Rank the resampled multiset exactly, including duplicate values and tie groups."""
    levels = np.unique(values)
    groups = np.searchsorted(levels, values)
    if len(levels) == len(values):
        mass = weights[:, np.argsort(values)]
    else:
        mass = weights @ (groups[:, None] == np.arange(len(levels)))
    return (np.cumsum(mass, axis=1) - (mass - 1) / 2)[:, groups]


def infer(part: pd.DataFrame, signal: str, priorities: np.ndarray,
          class_draws: np.ndarray | None) -> dict[str, float | int]:
    """Use shared class permutations across strata and resample entire class blocks."""
    part = part.dropna(subset=[signal, "transfer_recall"]).reset_index(drop=True)
    n = len(part)
    if n == 0:
        return {"n_rows": 0, "n_classes": 0, "rho": np.nan, "p": np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "n_bootstrap_defined": 0}
    x, y = part[signal].to_numpy(), part.transfer_recall.to_numpy()
    classes = part["class_code"].to_numpy()
    x_rank, y_rank = rankdata(x), rankdata(y)
    weights = np.ones((1, n))
    rho = correlation(x_rank[None, :], y_rank[None, :], weights)[0]
    p, low, high, defined = np.nan, np.nan, np.nan, 0
    if np.isfinite(rho):
        permuted = np.empty((len(priorities), n))
        for group in part.groupby(STRATUM, sort=False).indices.values():
            ordered = group[np.argsort(classes[group])]
            donors = np.argsort(priorities[:, classes[ordered]], axis=1)
            permuted[:, ordered] = y_rank[ordered][donors]
        sample_rho = correlation(x_rank[None, :], permuted, weights)
        assert np.isfinite(sample_rho).all()
        p = (1 + np.count_nonzero(np.abs(sample_rho) >= abs(rho) - 1e-14)) / (1 + len(priorities))
        if class_draws is not None:
            unique, repeat = np.unique(class_draws, axis=0, return_counts=True)
            w = unique[:, classes]
            boot = correlation(weighted_midranks(x, w), weighted_midranks(y, w), w)
            boot = np.repeat(boot, repeat)
            valid = boot[np.isfinite(boot)]
            defined = len(valid)
            if defined:
                low, high = np.quantile(valid, [.025, .975])
    return {"n_rows": n, "n_classes": len(np.unique(classes)), "rho": rho, "p": p,
            "ci_low": low, "ci_high": high, "n_bootstrap_defined": defined}


def main() -> None:
    """Write both complete and zero-both sensitivity analyses."""
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(BASE / "class_drift_all_models_v1/class_drift.csv")
    assert len(frame) == 490 and (frame.groupby(STRATUM).size() == 7).all()
    by_class = frame.groupby(["model", "seed", "class"])["transfer_recall"]
    assert by_class.size().eq(2).all()
    frame["both_directions_zero"] = by_class.transform(lambda s: s.eq(0).all())
    frame["class_code"] = pd.Categorical(frame["class"]).codes
    k = frame["class"].nunique()
    rng = np.random.default_rng(RANDOM_STATE)
    priorities = np.stack([rng.permutation(k) for _ in range(SHUFFLES)])
    class_draws = rng.multinomial(k, np.full(k, 1 / k), size=BOOTSTRAPS)
    rows = []
    for scope, selected in (("full", frame), ("exclude_zero_both", frame[~frame.both_directions_zero])):
        for signal in SIGNALS:
            for keys, part in selected.groupby(STRATUM):
                rows.append({
                    "scope": scope, "signal": signal, "aggregation": "model_direction_seed",
                    **dict(zip(STRATUM, keys, strict=True)), **infer(part, signal, priorities, None),
                })
            for keys, part in selected.groupby(["model", "source", "target"]):
                rows.append({
                    "scope": scope, "signal": signal, "aggregation": "model_direction",
                    **dict(zip(["model", "source", "target"], keys, strict=True)),
                    **infer(part, signal, priorities, class_draws),
                })
            rows.append({"scope": scope, "signal": signal, "aggregation": "pooled",
                         **infer(selected, signal, priorities, class_draws)})
    result = pd.DataFrame(rows)
    result["permutations_planned"] = SHUFFLES
    result["bootstrap_planned"] = np.where(result.aggregation.ne("model_direction_seed"), BOOTSTRAPS, 0)
    result.to_csv(OUT / "spearman_inference.csv", index=False)
    frame.to_csv(OUT / "class_filter_audit.csv", index=False)

    main_signal = result.query("signal == 'shap_spearman' and aggregation == 'model_direction'").copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True, layout="constrained")
    for ax, (source, part) in zip(axes, main_signal.groupby("source"), strict=True):
        for scope, shift, color in (("full", -.1, "#235984"), ("exclude_zero_both", .1, "#a94317")):
            subset = part[part.scope.eq(scope)].sort_values("model")
            y = np.arange(len(subset)) + shift
            ax.hlines(y, subset.ci_low, subset.ci_high, color=color, alpha=.65)
            ax.scatter(subset.rho, y, label=scope.replace("_", " "), color=color, s=20)
        ax.axvline(0, color="grey", linewidth=.8)
        ax.set(title=f"{source} → {part.target.iloc[0]}", xlabel="Spearman rho (class bootstrap 95% CI)",
               yticks=np.arange(len(subset)), yticklabels=subset.model, xlim=(-1.03, 1.03))
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(OUT / "rank_recall_intervals.png", dpi=170)


if __name__ == "__main__":
    main()
