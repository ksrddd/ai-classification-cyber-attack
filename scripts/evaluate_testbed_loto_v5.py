"""Fit fold-local IDS estimators and export paired, directional diagnostics."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.prepare_testbed_loto_v5 import CACHE, CONFIG, OUT, V4
from scripts.run_f1_estimator_comparison import EPSILON
from scripts.run_testbed_loto_v4 import BED, CFG, KEY, PAIRS as DIRECTIONS

LOGGER = logging.getLogger(__name__)
METRICS = ("attack_recall", "fpr")
TRUTH_METRICS = (*METRICS, "balanced_accuracy")
IDENTITY = [*KEY, "partition"]
FOLD = ["protocol", "panel", "heldout_testbed"]
GROUP = [*FOLD, "source", "target", "metric", "estimator"]
TOLERANCE = CONFIG["comparison_tolerance"]
CORE = "ridge_no_drift"
DRIFT = "ridge_with_drift"
RATE = "pred_attack_rate"


def save(name: str, rows: pd.DataFrame) -> None:
    """Write a result artifact preserving undefined values."""
    rows.to_csv(OUT / f"{name}.csv", index=False, na_rep="N/A")


def cache_table(pattern: str, **options: object) -> pd.DataFrame:
    """Read and concatenate a homogeneous set of per-dataset artifacts."""
    return pd.concat([pd.read_csv(path, **options) for path in sorted(CACHE.glob(pattern))],
                     ignore_index=True)


def load_data() -> dict:
    """Load blind and truth tables separately and verify expanded v4 old windows."""
    archived_b, archived_y = (pd.read_csv(V4 / f"window_{suffix}.csv").assign(partition="evaluation")
                              for suffix in ("blind", "truth"))
    tpr, fpr = archived_b.source_validation_attack_recall, archived_b.source_validation_fpr
    delta = tpr - fpr
    archived_b["bbse_pre_clip"] = ((archived_b[RATE] - fpr) / delta).where(delta.abs().gt(EPSILON))
    archived_b["bbse_separation_available"] = delta.abs().gt(EPSILON)
    np.testing.assert_allclose(archived_b.bbse_pre_clip.clip(0, 1), archived_b.bbse_prevalence,
                               atol=TOLERANCE, rtol=0, equal_nan=True)
    full_b, full_y, strict_b, strict_y = [
        cache_table(f"{protocol}.*.{suffix}.csv")
        for protocol in ("v4_full", "strict_temporal") for suffix in ("blind", "truth")]
    checks = []
    for current, archived in ((full_b, archived_b), (full_y, archived_y)):
        selected = full_b.loc[full_b.v4_window_id.notna(), [*KEY, "v4_window_id"]]
        old = current.drop(columns="v4_window_id", errors="ignore").merge(selected, on=KEY, validate="one_to_one")
        old = old.drop(columns="window_id").rename(columns={"v4_window_id": "window_id"}).set_index(KEY).sort_index()
        original = archived.query("panel != 'mixed'").set_index(KEY).sort_index()
        assert old.index.equals(original.index)
        for field in old.select_dtypes(include="number"):
            difference = (old[field] - original[field]).abs().max()
            np.testing.assert_allclose(old[field], original[field], atol=TOLERANCE, rtol=0, equal_nan=True)
            checks.append(dict(field=field, n=len(old), max_absolute_difference=difference))
    save("v4_frozen_source_reproduction", pd.DataFrame(checks))
    return {"v4_original": (archived_b, archived_y), "v4_full": (full_b, full_y),
            "strict_temporal": (strict_b, strict_y)}


def features(metric: str, include_drift: bool) -> dict[str, list[str]]:
    """Declare metric-specific Ridge inputs and the original archived drift check."""
    columns = [f"{method}_{metric}" if method != RATE else RATE for method in CFG["ridge_core"]]
    result = {CORE: columns, "ridge_predicted_attack_rate_only": [RATE],
              "ridge_raw_only": [f"raw_{metric}"], "ridge_sigmoid_only": [f"sigmoid_{metric}"],
              "ridge_without_bbse": [name for name in columns if not name.startswith("bbse_")]}
    if include_drift:
        result[DRIFT] = [*columns, *CFG["drift_features"]]
    return result


def clip_flag(values: np.ndarray) -> np.ndarray:
    """Distinguish strict clipping, unchanged endpoints and undefined values."""
    return np.select([values < 0, values > 1, np.isnan(values)],
                     ["below_zero", "above_one", "undefined"], default="in_range")


def forecast(train: pd.DataFrame, test: pd.DataFrame, metric: str,
             original: bool) -> tuple[pd.DataFrame, list[dict]]:
    """Fit transformations and estimators only on the supplied fit outcomes."""
    truth = f"true_{metric}"
    train = train.dropna(subset=truth)
    direct = {name: test[f"{name}_{metric}"].to_numpy()
              for name in [*CFG["direct_estimators"], "source_validation"]}
    direct["fold_median"] = np.repeat(train[truth].median(), len(test))
    if metric in METRICS:
        direct.update(predicted_attack_fraction=test[RATE].to_numpy(),
                      constant_0=np.zeros(len(test)), constant_1=np.ones(len(test)))
    else:
        direct = {name: values for name, values in direct.items() if name != "fold_median"}
    frames = [test[KEY].assign(metric=metric, estimator=name, prediction=values,
                              n_fit=len(train) if name == "fold_median" else 0,
                              pre_clip_prediction=np.nan, clipping_flag="not_applicable")
              for name, values in direct.items()]
    missing = []
    for name, columns in features(metric, original).items():
        if metric not in METRICS and name not in (CORE, DRIFT):
            continue
        pre = np.full(len(test), np.nan)
        if len(train):
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler(), Ridge(alpha=CFG["ridge_alpha"]))
            model.fit(train[columns], train[truth])
            pre = model.predict(test[columns])
        final = np.clip(pre, 0, 1)
        frames.append(test[KEY].assign(metric=metric, estimator=name, prediction=final, n_fit=len(train),
                                      pre_clip_prediction=pre, clipping_flag=clip_flag(pre)))
        missing.extend(dict(metric=metric, estimator=name, feature=column, n_fit=len(train),
                            n_test=len(test), n_missing_fit=int(train[column].isna().sum()),
                            n_missing_test=int(test[column].isna().sum()),
                            all_fit_values_missing=bool(len(train) and train[column].isna().all()))
                       for column in columns)
    return pd.concat(frames, ignore_index=True), missing


def fold_predictions(data: dict) -> pd.DataFrame:
    """Select fit directions by LOTO and forecast before attaching evaluation labels."""
    frames, all_manifests, missingness = [], [], []
    original_manifest = pd.read_csv(V4 / "split_manifest.csv")
    for protocol in CONFIG["protocols"]:
        is_original = protocol == "v4_original"
        strict = protocol == "strict_temporal"
        destination = protocol if is_original or strict else "v4_full"
        fit_source = "v4_original" if protocol == "v4_full_frozen" else destination
        evaluation_b, evaluation_y = data[destination]
        fit_b, fit_y = data[fit_source]
        panels = CFG["families"] if is_original else ("chronological", "row_order_sensitivity")
        for panel in panels:
            for held in CFG["testbeds"]:
                state = dict(protocol=protocol, panel=panel, heldout_testbed=held)
                old_manifest = original_manifest.query("panel == @panel and heldout_testbed == @held")
                if old_manifest.empty or (strict and panel != "chronological"):
                    continue
                manifest_start = len(all_manifests)
                lookup = old_manifest.set_index(["source", "target"])
                fit_parts, test_parts = [], []
                for source, target in DIRECTIONS:
                    old_role = lookup.loc[(source, target)]
                    blocked = strict and "ids2017" in (source, target)
                    role = old_role.role.split("_")[0]
                    observed = old_role.observed_panel
                    partition = "ridge_fit" if strict and role == "train" else "evaluation"
                    pool = fit_b if role == "train" else evaluation_b
                    selected = pool.query("source == @source and target == @target and panel == @observed "
                                          "and partition == @partition") if role != "excluded" and not blocked else pool.iloc[:0]
                    if role == "train" and len(selected):
                        assert held not in (BED[source], BED[target])
                        fit_parts.append(selected)
                    if role == "test" and len(selected):
                        assert BED[target] == held
                        test_parts.append(selected)
                    if is_original:
                        assert len(selected) == old_role.n_windows
                    all_manifests.append(state | dict(source=source, target=target, source_testbed=BED[source],
                                                     target_testbed=BED[target], observed_panel=observed,
                                                     partition=partition, role=role, n_windows=len(selected),
                                                     data_protocol=fit_source if role == "train" else destination,
                                                     status=("timestamp_unavailable" if blocked else "used" if len(selected)
                                                             else "loto_excluded" if role == "excluded"
                                                             else "no_scored_windows")))
                if not test_parts:
                    for row in all_manifests[manifest_start:]:
                        if row["status"] == "used":
                            row["status"] = "eligible_no_evaluation"
                    continue
                train_blind = pd.concat(fit_parts, ignore_index=True) if fit_parts else fit_b.iloc[:0]
                train = train_blind.merge(fit_y, on=IDENTITY, validate="one_to_one")
                assert len(train) == len(train_blind)
                test = pd.concat(test_parts, ignore_index=True)
                if fit_source == destination:
                    assert test[IDENTITY].merge(train[IDENTITY], on=IDENTITY).empty
                for metric in TRUTH_METRICS if is_original else METRICS:
                    estimates, missing = forecast(train, test, metric, is_original)
                    frames.append(estimates.assign(**state))
                    missingness.extend(state | row for row in missing)
        save_forecasts = pd.concat([frame for frame in frames if frame.protocol.iloc[0] == protocol], ignore_index=True)
        save(f"blind_forecasts_{protocol}", save_forecasts)
    manifest = pd.DataFrame(all_manifests)
    save("split_manifest", manifest)
    (OUT / "split_manifest.json").write_text(manifest.to_json(orient="records", indent=2) + "\n")
    save("ridge_feature_missingness", pd.DataFrame(missingness))
    scored = []
    for protocol in CONFIG["protocols"]:
        destination = protocol if protocol in data else "v4_full"
        b, y = data[destination]
        forecasts = pd.concat([frame for frame in frames if frame.protocol.iloc[0] == protocol])
        y = y.query("partition == 'evaluation'").drop(columns="partition")
        joined = forecasts.merge(y, on=KEY, validate="many_to_one").merge(
            b.query("partition == 'evaluation'")[[*KEY, RATE, "bbse_pre_clip", "bbse_prevalence",
                                                  "bbse_separation_available"]], on=KEY, validate="many_to_one")
        assert len(joined) == len(forecasts)
        joined["actual"] = np.nan
        for metric in TRUTH_METRICS:
            mask = joined.metric.eq(metric)
            joined.loc[mask, "actual"] = joined.loc[mask, f"true_{metric}"]
        joined["n_attack"] = joined.tp + joined.fn
        joined["n_benign"] = joined.fp + joined.tn
        np.testing.assert_allclose(joined[RATE], (joined.tp + joined.fp) / (joined.n_attack + joined.n_benign),
                                   atol=TOLERANCE, rtol=0)
        joined["support"] = joined.n_attack.where(joined.metric.eq(METRICS[0]), joined.n_benign)
        joined["signed_error"] = joined.prediction - joined.actual
        joined["absolute_error"] = joined.signed_error.abs()
        scored.append(joined.drop(columns=[f"true_{metric}" for metric in TRUTH_METRICS]))
    return pd.concat(scored, ignore_index=True)


def verify_published(scored: pd.DataFrame) -> None:
    """Reproduce published v4 direct endpoint forecasts and both Ridge variants."""
    archived = pd.read_csv(V4 / "raw_window_predictions.csv").query("variant == 'direct'")
    match_key = [*KEY, "heldout_testbed", "metric", "estimator"]
    merged = scored.query("protocol == 'v4_original'").merge(archived[match_key + ["prediction", "n_fit"]],
             on=match_key, validate="one_to_one", suffixes=("", "_v4"))
    check = merged[merged.metric.isin(METRICS) | merged.estimator.isin([CORE, DRIFT])]
    np.testing.assert_allclose(check.prediction, check.prediction_v4, atol=TOLERANCE, rtol=0, equal_nan=True)
    np.testing.assert_array_equal(check.n_fit, check.n_fit_v4)
    ridge = check[check.estimator.isin([CORE, DRIFT])]
    assert len(ridge) == len(archived[archived.estimator.isin([CORE, DRIFT])]) == 5184
    summary = check.assign(delta=(check.prediction - check.prediction_v4).abs()).groupby(
        ["panel", "metric", "estimator"], as_index=False).agg(
        n=("prediction", "size"), n_defined=("prediction", "count"), max_absolute_difference=("delta", "max"))
    save("v4_forecast_reproduction", summary)


def statistics(rows: pd.DataFrame) -> dict:
    """Measure estimator coverage, directional rank correlation and errors."""
    valid = rows.dropna(subset=["actual", "prediction"])
    actual = valid.actual
    pred = valid.source_validation_rank if rows.estimator.iloc[0] == "bbse" else valid.prediction
    issues = []
    if len(valid) < 2:
        issues.append("fewer_than_two_pairs")
    else:
        if actual.nunique() == 1:
            issues.append("constant_actual")
        if pred.nunique() == 1:
            issues.append("constant_prediction")
    rho = np.nan if issues else actual.rank().corr(pred.rank())
    return dict(n_windows=len(rows), n_actual_defined=int(rows.actual.count()),
                n_prediction_defined=int(rows.prediction.count()), n_paired=len(valid),
                mae=valid.absolute_error.mean(), spearman=rho, rho_unavailable=";".join(issues),
                mean_signed_error=valid.signed_error.mean())


def analysis_tables(scored: pd.DataFrame) -> None:
    """Export support sensitivity, common-window errors and signed Recall by bin."""
    scored = scored[scored.metric.isin(METRICS)].copy()
    base_key = [*FOLD, "source", "target", "window_id", "metric"]
    source = scored.query("estimator == 'source_validation'").set_index(base_key).prediction
    scored = scored.join(source.rename("source_validation_rank"), on=base_key, validate="many_to_one")
    summary, bins, paired, near = [], [], [], []
    layouts = {"direction": GROUP, "heldout_testbed": [*FOLD, "metric", "estimator"],
               "pooled": ["protocol", "panel", "metric", "estimator"]}
    for scope, key in layouts.items():
        for keys, block in scored.groupby(key, sort=False):
            ident = dict(zip(key, keys, strict=True), scope=scope)
            for threshold in CONFIG["support_thresholds"]:
                selected = block[block.support.ge(threshold)]
                scores = statistics(selected) if len(selected) else dict(
                    n_windows=0, n_actual_defined=0, n_prediction_defined=0, n_paired=0,
                    mae=np.nan, spearman=np.nan, rho_unavailable="fewer_than_two_pairs", mean_signed_error=np.nan)
                summary.append(ident | scores | dict(minimum_class_support=threshold, n_before=len(block),
                               actual_undefined_before=int(block.actual.isna().sum())))
            kept = block[block[RATE].ge(CONFIG["near_all_benign_threshold"])]
            near.append(ident | dict(n_before=len(block), n_after=len(kept), n_paired=int(kept.absolute_error.count()),
                                     mae=kept.absolute_error.mean()))
            if ident["metric"] == "attack_recall":
                edges = CONFIG["recall_bin_edges"]
                for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
                    mask = block.actual.ge(lo) & (block.actual.le(hi) if i == len(edges) - 2 else block.actual.lt(hi))
                    part = block[mask]
                    bins.append(ident | dict(lower=lo, upper=hi, upper_inclusive=i == len(edges) - 2,
                                 n_actual=len(part), n_paired=int(part.absolute_error.count()),
                                 mae=part.absolute_error.mean(), mean_signed_error=part.signed_error.mean()))
        strata = key[:-1]
        for keys, block in scored.groupby(strata, sort=False):
            identity = dict(zip(strata, keys, strict=True), scope=scope)
            index = ["heldout_testbed", *KEY, "support"]
            wide = block.pivot(index=index, columns="estimator", values="absolute_error")
            for threshold in CONFIG["support_thresholds"]:
                selected = wide[wide.index.get_level_values("support") >= threshold]
                for comparison in sorted(set(wide) - {CORE}):
                    common = selected[[CORE, comparison]].dropna()
                    delta = (common[CORE] - common[comparison]).mean()
                    result = ("undefined" if pd.isna(delta) else "tie" if abs(delta) <= TOLERANCE
                              else "ridge_wins" if delta < 0 else "ridge_loses")
                    paired.append(identity | dict(minimum_class_support=threshold, comparison=comparison,
                                  n_windows=len(selected), n_ridge=int(selected[CORE].count()),
                                  n_comparison=int(selected[comparison].count()), n_paired=len(common),
                                  ridge_mae=common[CORE].mean(), comparison_mae=common[comparison].mean(),
                                  delta_mae=delta, outcome=result))
    summary = pd.DataFrame(summary)
    save("metrics", summary.query("minimum_class_support == 0"))
    save("class_support_sensitivity", summary)
    save("recall_bins", pd.DataFrame(bins))
    save("near_all_benign_sensitivity", pd.DataFrame(near))
    paired = pd.DataFrame(paired)
    index = ["scope", *FOLD, "source", "target", "metric", "comparison"]
    zero = paired.query("minimum_class_support == 0")[index + ["outcome"]]
    paired = paired.merge(zero.rename(columns={"outcome": "outcome_at_support_zero"}),
                          on=index, validate="many_to_one")
    paired["outcome_changed"] = paired.outcome.ne(paired.outcome_at_support_zero)
    save("paired_ridge_comparisons", paired)
    save("support_conclusion_changes", paired[paired.outcome_changed])


def clipping(scored: pd.DataFrame) -> None:
    """Report actual pre-clip Ridge predictions and BBSE prevalence separately."""
    basis = [*FOLD, *KEY, "metric", "estimator", "actual"]
    # panel appears in both FOLD and KEY
    basis = list(dict.fromkeys(basis))
    rows = scored.loc[scored.clipping_flag.ne("not_applicable"),
                     [*basis, "pre_clip_prediction", "prediction", "clipping_flag"]]
    prev = scored.query("estimator == 'bbse' and metric == 'attack_recall'").copy()
    prev["metric"] = "bbse_attack_prevalence"
    prev["actual"] = prev.n_attack / (prev.n_attack + prev.n_benign)
    prev["pre_clip_prediction"] = prev.bbse_pre_clip
    prev["prediction"] = prev.bbse_prevalence
    prev["clipping_flag"] = clip_flag(prev.pre_clip_prediction.to_numpy())
    both = pd.concat([rows, prev[rows.columns]], ignore_index=True)
    save("clipping_predictions", both)
    both["defined"] = both.pre_clip_prediction.notna()
    for flag in ("below_zero", "above_one", "undefined"):
        both[flag] = both.clipping_flag.eq(flag)
    summary = both.groupby(GROUP, as_index=False).agg(
        n_windows=("defined", "size"), n_defined=("defined", "sum"), n_below_zero=("below_zero", "sum"),
        n_above_one=("above_one", "sum"), n_undefined=("undefined", "sum"))
    summary["n_clipped"] = summary.n_below_zero + summary.n_above_one
    summary["fraction_of_defined"] = summary.n_clipped / summary.n_defined.replace(0, np.nan)
    save("clipping_summary", summary)
    bbse = scored.query("estimator == 'bbse' and metric in @METRICS").assign(
        defined=lambda df: df.prediction.notna(),
        at_boundary=lambda df: df.bbse_prevalence.isin([0, 1]))
    save("bbse_coverage", bbse.groupby(GROUP, as_index=False).agg(
        n=("defined", "size"), n_defined=("defined", "sum"), n_separated=("bbse_separation_available", "sum"),
        n_boundary_prevalence=("at_boundary", "sum")).assign(direct_fallback="none", ridge_missing="fit_median"))


def main() -> None:
    """Run estimator reproduction, ablation and analysis tables."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = load_data()
    for key, (blind, truth) in data.items():
        if key != "v4_original":
            save(f"{key}_window_blind", blind)
            save(f"{key}_window_truth", truth)
    scored = fold_predictions(data)
    verify_published(scored)
    save("predictions", scored)
    analysis_tables(scored)
    clipping(scored)
    LOGGER.info("Completed %s forecasts", len(scored))


if __name__ == "__main__":
    main()
