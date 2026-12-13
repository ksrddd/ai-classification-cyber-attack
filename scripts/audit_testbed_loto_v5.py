"""Publish temporal scope, window coverage and exact membership comparisons."""
from __future__ import annotations

from itertools import combinations
import importlib.metadata
import json
import platform
import subprocess

import numpy as np
import pandas as pd

from scripts.evaluate_testbed_loto_v5 import CORE, METRICS, TOLERANCE, cache_table, save
from scripts.prepare_testbed_loto_v5 import CONFIG_PATH, OUT, ROOT, STRICT, V4, digest


def temporal(members: pd.DataFrame, manifest: pd.DataFrame) -> None:
    """Check windows against row roles and audit time order on comparable clocks."""
    audit = cache_table("*.strict_audit.csv", dtype=str)
    row_types = {column: "Int64" for column in ("order", "finish")}
    strict = cache_table("*.strict_rows.csv.gz", dtype=row_types)
    assert not strict.duplicated(["dataset", "row_id"]).any()
    strict.to_csv(OUT / "strict_row_split_manifest.csv.gz", index=False)
    cache_table("*.v4_rows.csv.gz").to_csv(OUT / "v4_row_split_manifest.csv.gz", index=False)
    save("v4_temporal_audit", cache_table("*.v4_audit.csv"))
    save("strict_temporal_audit", audit)
    save("strict_source_model_status", cache_table("*.strict_model_status.csv"))
    save("strict_fitted_features", cache_table("*.strict_features.csv"))
    check = members.query("protocol == 'strict_temporal'").merge(
        strict, on=["dataset", "row_id", "partition"], validate="one_to_one", suffixes=("", "_split"))
    assert len(check) == members.protocol.eq("strict_temporal").sum()
    assert check.capture.eq(check.capture_split).all()
    assert check.order.eq(check.order_split).all() and check.finish.eq(check.finish_split).all()
    checks = []
    for keys, cohort in strict.groupby(["dataset", "capture"], sort=False):
        dataset, capture = keys
        for earlier, later in combinations(STRICT, 2):
            left = cohort[cohort.partition.eq(earlier)]
            right = cohort[cohort.partition.eq(later)]
            end = int(left.finish.max()) if len(left) else None
            start = int(right.order.min()) if len(right) else None
            overlap = len(set(left.row_id) & set(right.row_id))
            status = "pass" if end is not None and start is not None and end < start else "empty_partition"
            if end is not None and start is not None:
                assert status == "pass"
            assert overlap == 0
            checks.append(dict(dataset=dataset, capture=capture, earlier=earlier, later=later, n_earlier=len(left),
                               n_later=len(right), last_finish=str(end) if end is not None else "",
                               first_start=str(start) if start is not None else "",
                               overlap_rows=overlap, status=status))
    save("strict_temporal_role_pairs", pd.DataFrame(checks))
    limits = []
    for dataset, cohort in strict.groupby("dataset"):
        for earlier, later in combinations(STRICT, 2):
            left = cohort[cohort.partition.eq(earlier)]
            right = cohort[cohort.partition.eq(later)]
            if left.empty or right.empty:
                continue
            end, start = int(left.finish.max()), int(right.order.min())
            limits.append(dict(dataset=dataset, earlier=earlier, later=later, n_earlier=len(left),
                               n_later=len(right), last_finish=end, first_start=start,
                               n_captures=cohort.capture.nunique(), row_overlap=0,
                               recorded_time_pass=end < start,
                               clock_scope="same_recorded_clock_single_capture" if cohort.capture.nunique() == 1
                               else "recorded_local_calendar_across_captures"))
    save("strict_dataset_recorded_time_comparison", pd.DataFrame(limits))
    cuts = audit[["dataset", "capture", "cut_ridge_eval"]].drop_duplicates().dropna()
    check = check.merge(cuts, on=["dataset", "capture"], validate="many_to_one")
    assert len(check) == members.protocol.eq("strict_temporal").sum()
    eval_rows = check.partition.eq("evaluation")
    boundary = check.cut_ridge_eval.astype("int64")
    assert check.loc[eval_rows, "order"].ge(boundary[eval_rows]).all()
    assert check.loc[~eval_rows, "finish"].lt(boundary[~eval_rows]).all()
    window_checks = check.groupby(["dataset", "capture", "partition"], as_index=False).agg(
        rows=("row_id", "size"), windows=("window_id", "nunique"),
        min_start=("order", "min"), max_finish=("finish", "max"))
    save("strict_window_temporal_checks", window_checks.assign(all_members_match_partition=True, cutoff_pass=True))
    scopes = []
    for (held, source, target), block in manifest.query(
            "protocol == 'strict_temporal' and role == 'test'").groupby(["heldout_testbed", "source", "target"]):
        n = int(block.n_windows.sum())
        fit = manifest.query("protocol == 'strict_temporal' and heldout_testbed == @held and role == 'train' and n_windows > 0")
        assert held not in set(fit.source_testbed) | set(fit.target_testbed)
        scopes.append(dict(heldout_testbed=held, source=source, target=target, n_evaluation_windows=n,
                           n_ridge_fit_windows=int(fit.n_windows.sum()),
                           n_ridge_fit_targets=fit.target.nunique(),
                           classifier_source_clock_scope="within_capture" if n else "unavailable",
                           sigmoid_source_clock_scope="within_capture" if n else "unavailable",
                           baseline_validation_clock_scope="within_capture" if n else "unavailable",
                           ridge_fit_target_clock_scope="within_capture_on_each_fit_dataset" if n else "unavailable",
                           ridge_fit_vs_heldout_eval_row_overlap=0 if n else None,
                           ridge_fit_vs_heldout_eval_shared_captures=0 if n else None,
                           across_datasets_or_testbeds="unverified_cross_clock_or_replay_origin" if n else "unavailable"))
    save("strict_claim_scope_by_direction", pd.DataFrame(scopes))


def coverage(members: pd.DataFrame, manifest: pd.DataFrame, scored: pd.DataFrame) -> None:
    """Inventory candidate blocks, leftovers, available directions and class denominators."""
    counts = cache_table("*.coverage.csv")
    v4_full = counts.query("protocol == 'v4_full'").copy()
    original = v4_full.assign(protocol="v4_original", excluded_spacing=lambda rows: rows.used - rows.selected_v4,
                              used=lambda rows: rows.selected_v4)
    all_counts = pd.concat([original, counts.assign(excluded_spacing=0)], ignore_index=True)
    all_counts.loc[all_counts.protocol.eq("v4_full"), "protocol"] = "v4_full_frozen"
    all_counts = pd.concat([all_counts, all_counts.query("protocol == 'v4_full_frozen'").assign(
        protocol="v4_full_refit")], ignore_index=True)
    save("coverage_by_capture", all_counts)
    groups = ["protocol", "panel", "dataset", "partition"]
    fields = ["candidate", "eligible", "used", "pool_rows", "excluded_spacing",
              "excluded_incomplete", "remainder_rows"]
    aggregate = all_counts.groupby(groups, as_index=False)[fields].sum()
    detail = manifest.query("role == 'test' and panel != 'mixed'").merge(
        aggregate.rename(columns={"dataset": "target"}), on=["protocol", "panel", "target", "partition"],
        how="left", validate="many_to_one")
    truth = scored.query("metric == 'attack_recall' and estimator == @CORE")
    support = truth.groupby(["protocol", "panel", "source", "target"], as_index=False).agg(
        n_attack_zero=("n_attack", lambda n: int(n.eq(0).sum())),
        n_benign_zero=("n_benign", lambda n: int(n.eq(0).sum())),
        attack_min=("n_attack", "min"), attack_max=("n_attack", "max"),
        benign_min=("n_benign", "min"), benign_max=("n_benign", "max"))
    detail["available_but_unscored"] = detail.used - detail.n_windows
    save("coverage_by_direction", detail.merge(support, on=["protocol", "panel", "source", "target"],
                                               how="left", validate="one_to_one"))
    archived = pd.read_csv(V4 / "window_membership.csv.gz").rename(columns={"origin": "v4_origin"})
    archived = archived.assign(protocol="v4_original", partition="evaluation")
    pd.concat([archived, members], ignore_index=True).to_csv(OUT / "window_membership.csv.gz", index=False)

    geometry = members.groupby(["protocol", "partition", "dataset", "window_id"], sort=False, as_index=False).agg(
        capture=("capture", "first"), n=("row_id", "size"), min_start=("order", "min"),
        max_start=("order", "max"), max_finish=("finish", "max"), captures=("capture", "nunique"))
    assert geometry.captures.eq(1).all()
    for artifact in ("v4_full", "strict_temporal"):
        truth = pd.read_csv(OUT / f"{artifact}_window_truth.csv")
        supports = truth.assign(n_attack=truth.tp + truth.fn, n_benign=truth.fp + truth.tn)[
            ["target", "partition", "window_id", "n_attack", "n_benign"]].drop_duplicates()
        assert not supports.duplicated(["target", "partition", "window_id"]).any()
        enriched = geometry.query("protocol == @artifact").merge(
            supports.rename(columns={"target": "dataset"}), how="left",
            on=["dataset", "partition", "window_id"], validate="one_to_one")
        save(f"{artifact}_window_geometry", enriched)


def membership_comparison(members: pd.DataFrame, scored: pd.DataFrame) -> None:
    """Compare coverage by row identity and score only exact set matches."""
    datasets, matches = [], []
    for dataset, windows in members.query("partition == 'evaluation'").groupby("dataset"):
        left = windows.query("protocol == 'v4_full'")
        right = windows.query("protocol == 'strict_temporal'")
        if right.empty:
            datasets.append(dict(dataset=dataset, v4_windows=left.window_id.nunique(),
                                 status="strict_unavailable"))
            continue
        left_rows, right_rows = set(left.row_id), set(right.row_id)
        members_by_block = {}
        for key, group in left.groupby("window_id"):
            members_by_block[tuple(sorted(group.row_id))] = key
        found = 0
        for key, group in right.groupby("window_id"):
            old = members_by_block.get(tuple(sorted(group.row_id)))
            if old is not None:
                matches.append(dict(target=dataset, v4_window_id=old, strict_window_id=key))
                found += 1
        datasets.append(dict(dataset=dataset, v4_windows=left.window_id.nunique(),
                             strict_windows=right.window_id.nunique(), same_membership_windows=found,
                             v4_rows=len(left_rows), strict_rows=len(right_rows),
                             shared_rows=len(left_rows & right_rows), v4_only_rows=len(left_rows - right_rows),
                             strict_only_rows=len(right_rows - left_rows),
                             jaccard=len(left_rows & right_rows) / len(left_rows | right_rows),
                             status="compared"))
    save("membership_overlap", pd.DataFrame(datasets))
    identity = ["target", "v4_window_id", "strict_window_id"]
    pairs = pd.DataFrame(matches, columns=identity)
    save("exact_membership_windows", pairs)
    compare = ["source", "target", "window_id", "metric", "estimator", "prediction", "actual",
               "n_attack", "n_benign", "absolute_error"]
    strict = scored.query("protocol == 'strict_temporal'")[compare].rename(columns={"window_id": "strict_window_id"})
    old = scored.query("protocol == 'v4_full_refit'")[compare].rename(columns={"window_id": "v4_window_id"})
    overlap = pairs.merge(old, on=["target", "v4_window_id"]).merge(
        strict, on=["source", "target", "strict_window_id", "metric", "estimator"], suffixes=("_v4", "_strict"))
    if len(overlap):
        assert overlap.n_attack_v4.eq(overlap.n_attack_strict).all()
        assert overlap.n_benign_v4.eq(overlap.n_benign_strict).all()
    save("exact_membership_forecasts", overlap)
    matched = overlap.dropna(subset=["absolute_error_v4", "absolute_error_strict"])
    save("exact_membership_metrics", matched.groupby(["source", "target", "metric", "estimator"], as_index=False).agg(
        n_paired=("absolute_error_v4", "size"), mae_v4=("absolute_error_v4", "mean"),
        mae_strict=("absolute_error_strict", "mean")))

    strict_directions = strict[["source", "target"]].drop_duplicates()
    common = scored.query("protocol in ['strict_temporal', 'v4_full_refit'] and "
                          "panel == 'chronological' and metric in @METRICS").merge(
        strict_directions, on=["source", "target"], validate="many_to_one")
    save("common_direction_protocol_metrics", common.groupby(["protocol", "metric", "estimator"], as_index=False).agg(
        n_windows=("absolute_error", "size"), n_scored=("absolute_error", "count"), mae=("absolute_error", "mean")))

    mapping = members.query("protocol == 'v4_full'").dropna(subset=["v4_window_id"])[
        ["dataset", "window_id", "v4_window_id"]].drop_duplicates().rename(columns={"dataset": "target"})
    frozen = scored.query("protocol == 'v4_full_frozen'")[compare].merge(mapping, on=["target", "window_id"])
    original = scored.query("protocol == 'v4_original'")[compare].rename(columns={"window_id": "v4_window_id"})
    check = frozen.merge(original, on=["source", "target", "v4_window_id", "metric", "estimator"],
                         validate="one_to_one", suffixes=("_frozen", "_original"))
    np.testing.assert_allclose(check.prediction_frozen, check.prediction_original, atol=TOLERANCE, rtol=0, equal_nan=True)
    np.testing.assert_allclose(check.actual_frozen, check.actual_original, atol=TOLERANCE, rtol=0, equal_nan=True)
    check["delta"] = (check.prediction_frozen - check.prediction_original).abs()
    save("frozen_original_window_check", check.groupby(["metric", "estimator"], as_index=False).agg(
        n=("delta", "size"), n_defined=("delta", "count"), max_absolute_difference=("delta", "max")))


def provenance() -> None:
    """Capture source identities and dependency versions needed to rerun v5."""
    (OUT / "config.json").write_bytes(CONFIG_PATH.read_bytes())
    save("v4_input_sha256", cache_table("*.input.csv"))
    packages = ("lightgbm", "scikit-learn", "scipy", "numpy", "pandas", "joblib", "pyarrow", "shap")
    code = sorted((ROOT / "scripts").glob("*testbed_loto_v5.*"))
    plan = [ROOT / "PLAN_v5.md", CONFIG_PATH]
    details = dict(
        checkout_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        v4_source_commit=(V4 / "source_commit.txt").read_text().strip(), python=platform.python_version(),
        versions={package: importlib.metadata.version(package) for package in packages},
        working_code_sha256={str(path.relative_to(ROOT)): digest(path) for path in [*code, *plan]},
    )
    (OUT / "provenance.json").write_text(json.dumps(details, indent=2) + "\n")


def main() -> None:
    """Write temporal, coverage, membership and provenance evidence."""
    members = cache_table("*.window_membership.csv.gz", dtype={"finish": "Int64", "v4_window_id": "str"})
    manifest = pd.read_csv(OUT / "split_manifest.csv")
    scored = pd.read_csv(OUT / "predictions.csv")
    temporal(members, manifest)
    coverage(members, manifest, scored)
    membership_comparison(members, scored)
    provenance()


if __name__ == "__main__":
    main()
