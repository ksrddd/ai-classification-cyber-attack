"""Audit the saved v4 artifacts and generate verification data and figures."""
from __future__ import annotations

from collections.abc import Iterator
import hashlib
from io import BytesIO
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "results/crossdataset/testbed_loto_v4"
OUTPUT = ORIGINAL.with_name("testbed_loto_v4_verification")
TABLES = OUTPUT / "tables"
FIGURES = OUTPUT / "figures"
KEY = ["source", "target", "panel", "window_id"]
FOLD = ["panel", "heldout_testbed"]
METHODS = ["ridge_no_drift", "source_validation", "fold_median", "bbse", "constant_0", "constant_1"]
METRICS = ["attack_recall", "fpr"]
RIDGES = ["ridge_no_drift", "ridge_with_drift"]
LABELS = dict(zip(METHODS, ["Ridge", "Source", "Fold median", "BBSE", "Constant 0", "Constant 1"]))
COLORS = dict(zip(METHODS, ["#1261a0", "#c25317", "#378555", "#784da1", "#555555", "#a52850"]))
SHORT = {"ids2017": "CIC17", "ids2018": "CIC18", "cic_unsw_nb15": "CIC-UNSW",
         "NF-CSE-CIC-IDS2018-v3": "NF-2018", "NF-BoT-IoT-v3": "NF-BoT",
         "NF-ToN-IoT-v3": "NF-ToN", "NF-UNSW-NB15-v3": "NF-UNSW"}
SUPPORT = (0, 10, 50, 100)
PRED_ATTACK_LIMIT = 0.01
# Persisted CSV values can differ by a few floating-point rounding units.
ATOL = 1e-12
LOGGER = logging.getLogger(__name__)


def read(name: str) -> pd.DataFrame:
    """Read original numeric strings with round-trip precision."""
    return pd.read_csv(ORIGINAL / name, float_precision="round_trip")


def table(name: str, rows: pd.DataFrame | list[dict]) -> None:
    """Write a CSV with explicit unavailable values."""
    pd.DataFrame(rows).to_csv(TABLES / f"{name}.csv", index=False, na_rep="N/A")


def digest(path: Path) -> str:
    """Calculate a file hash without loading the entire file into memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git(*args: str) -> bytes:
    """Read the frozen Git snapshot."""
    return subprocess.check_output(["git", *args], cwd=ROOT)


def submission() -> None:
    """Verify original checksums and package exact archived files and source."""
    checks = []
    for record in (ORIGINAL / "SHA256SUMS.txt").read_text().splitlines():
        expected, relative = record.split(maxsplit=1)
        path = ROOT / relative
        actual = digest(path) if path.is_file() else "N/A"
        checks.append(dict(file=path.name, check="original_manifest", expected=expected,
                           actual=actual, status="OK" if actual == expected else "FAIL"))
    expected = (ORIGINAL / "config.sha256").read_text().split()[0]
    actual = digest(ORIGINAL / "config.json")
    checks.append(dict(file="config.json", check="config.sha256", expected=expected,
                       actual=actual, status="OK" if expected == actual else "FAIL"))
    commit = (ORIGINAL / "source_commit.txt").read_text().strip()
    assert git("rev-parse", commit).decode().strip() == commit
    paths = git("diff-tree", "--no-commit-id", "--name-only", "-r", commit, "--",
                "configs", "scripts").decode().splitlines()
    config = "configs/crossdataset_testbed_loto_v4.json"
    frozen = hashlib.sha256(git("show", f"{commit}:{config}")).hexdigest()
    checks.append(dict(file=config, check="git_config", expected=expected,
                       actual=frozen, status="OK" if expected == frozen else "FAIL"))
    table("integrity", checks)

    dest = OUTPUT / "submission"
    dest.mkdir(exist_ok=True)
    copies = ("audit_report.md", "split_manifest.csv", "split_manifest.json", "config.json",
              "config.sha256", "raw_window_predictions.csv", "source_commit.txt",
              "window_truth.csv", "window_membership.csv.gz", "tests.log", "reproducibility.md",
              "source_code_v4.patch", "SHA256SUMS.txt", "window_blind.csv", "window_geometry.csv",
              "source_inputs.csv", "fitted_features.csv", "config_frozen_ict.txt",
              "attack_label_mapping.csv", "feature_harmonization.csv", "resources.csv")
    for name in copies:
        if (ORIGINAL / name).is_file():
            shutil.copyfile(ORIGINAL / name, dest / name)

    supplements = [
        "scripts/shap_importance.py", "scripts/shap_round2.py",
        "scripts/dataset_vs_attack_importance.py", "scripts/run_crossdataset.py",
        "src/__init__.py", "src/config", "src/crossdataset",
        "src/data/__init__.py", "src/data/label_mapping.py",
        "src/ids2018/__init__.py", "src/ids2018/config.py",
        "src/ids2018/models.py", "src/ids2018/preprocessing.py",
    ]
    with tarfile.open(fileobj=BytesIO(git("archive", commit, *paths, *supplements))) as archive:
        archive.extractall(dest, filter="data")
    manifest = dest / "SHA256SUMS_submission.txt"
    files = sorted(path for path in dest.rglob("*") if path.is_file() and path != manifest)
    manifest.write_text("".join(f"{digest(path)}  {path.relative_to(dest).as_posix()}\n" for path in files))
    assert all((dest / name).read_bytes() == (ORIGINAL / name).read_bytes()
               for name in copies if (ORIGINAL / name).is_file())


def evidence() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Join exact windows and verify archived confusion counts and endpoint estimates."""
    truth = read("window_truth.csv")
    blind = read("window_blind.csv")
    raw = read("raw_window_predictions.csv").query("variant == 'direct'")
    assert not raw.duplicated([*KEY, "metric", "estimator"]).any()
    beds = raw[[*KEY, "heldout_testbed"]].drop_duplicates()
    base = truth.merge(blind, on=KEY, validate="one_to_one").merge(beds, on=KEY, validate="one_to_one")
    assert len(base) == len(truth) == len(blind)
    base["n_attack"] = base.tp + base.fn
    base["n_benign"] = base.fp + base.tn
    base["true_attack_fraction"] = base.n_attack / base.n_flows
    base["predicted_attack_fraction"] = (base.tp + base.fp) / base.n_flows
    base["low_pred_attack"] = base.predicted_attack_fraction.lt(PRED_ATTACK_LIMIT)
    base["fewest_class_flows"] = base[["n_attack", "n_benign"]].min(axis=1)
    assert base.n_flows.eq(base.n_attack + base.n_benign).all()
    np.testing.assert_allclose(base.predicted_attack_fraction, base.pred_attack_rate, atol=ATOL)
    assert set(base.heldout_testbed) == set(json.loads((ORIGINAL / "config.json").read_text())["testbeds"])
    geo = read("window_geometry.csv").rename(columns={"dataset": "target", "n": "n_flows"})
    layout = ["target", "panel", "window_id", "n_flows", "n_attack", "n_benign"]
    assert len(base.merge(geo[layout], on=layout, validate="many_to_one")) == len(base)
    assert len(base[layout].drop_duplicates()) == len(geo)
    support = base[[*KEY, "heldout_testbed", "n_flows", "n_attack", "n_benign",
                    "tp", "fp", "fn", "tn", "true_attack_fraction", "predicted_attack_fraction",
                    "low_pred_attack", "fewest_class_flows"]].copy()
    for cutoff in SUPPORT[1:]:
        for label in ("attack", "benign"):
            support[f"{label}_lt_{cutoff}"] = support[f"n_{label}"].lt(cutoff)
    table("window_class_support", support)
    table("nf_bot_window_support", support[support.target.eq("NF-BoT-IoT-v3")])
    table("predicted_attack_fraction", support)
    table("near_all_benign", support[support.low_pred_attack])

    wide = []
    for metric in METRICS:
        actual = base.tp / base.n_attack if metric == "attack_recall" else base.fp / base.n_benign
        np.testing.assert_allclose(actual, base[f"true_{metric}"], atol=ATOL, equal_nan=True)
        old = raw[raw.metric.eq(metric)].pivot(index=KEY, columns="estimator", values="prediction")
        matched = base.set_index(KEY).join(old, validate="one_to_one").reset_index()
        assert len(old) == len(base)
        for method in ("raw", "sigmoid", "bbse", "source_validation"):
            np.testing.assert_allclose(matched[method], matched[f"{method}_{metric}"],
                                       atol=ATOL, equal_nan=True)
        # Treat algebraically identical defined BBSE rates as exact ties for ranking.
        # Preserve the archived BBSE values for errors and its original missingness.
        matched["bbse_rank"] = matched.source_validation.where(matched.bbse.notna())
        wide.append(matched.assign(metric=metric, actual=actual.to_numpy(), constant_0=0., constant_1=1.))
    return base, pd.concat(wide, ignore_index=True), truth, raw


def groups(frame: pd.DataFrame) -> Iterator[tuple[dict, pd.DataFrame]]:
    """Yield per-direction, per-testbed and pooled groups, by panel and across panels."""
    full = pd.concat([frame, frame.assign(panel="all_panels")], ignore_index=True)
    layouts = {"direction": ["heldout_testbed", "source", "target"], "heldout_testbed": ["heldout_testbed"],
               "pooled": []}
    for scope, fields in layouts.items():
        names = ["panel", *fields]
        for values, part in full.groupby(names, sort=True):
            yield dict(scope=scope, **dict(zip(names, values))), part
        if scope == "heldout_testbed":
            yield dict(scope=scope, panel="chronological", heldout_testbed="CIC17"), full.iloc[:0]


def measure(actual: pd.Series, prediction: pd.Series) -> tuple[int, float, float]:
    """Evaluate only finite pairs and leave Spearman unavailable for constant inputs."""
    valid = actual.notna() & prediction.notna()
    x, y = actual[valid], prediction[valid]
    rho = spearmanr(x, y).statistic if x.nunique() > 1 and y.nunique() > 1 else np.nan
    return len(x), (x - y).abs().mean(), rho


def evaluations(wide: pd.DataFrame) -> None:
    """Summarize distributions, paired and available-case scores and sensitivity."""
    distribution, performance, comparisons, sensitivity, filtered = [], [], [], [], []
    low_counts, support_counts = [], []
    for info, group in groups(wide):
        distinct = group[group.metric.eq(METRICS[0])]
        low_counts.append(dict(info, n_windows=len(distinct), n_low=int(distinct.low_pred_attack.sum()),
                               n_remaining=int((~distinct.low_pred_attack).sum())))
        for cutoff in SUPPORT:
            attack = distinct.n_attack.lt(cutoff)
            benign = distinct.n_benign.lt(cutoff)
            support_counts.append(dict(info, cutoff=cutoff, n_windows=len(distinct), n_attack_low=int(attack.sum()),
                                       n_benign_low=int(benign.sum()), n_either_low=int((attack | benign).sum()),
                                       n_remaining=int((~attack & ~benign).sum())))
        for metric in METRICS:
            windows = group[group.metric.eq(metric)]
            for key in ("actual", "ridge_no_drift"):
                values = windows[key].dropna()
                distribution.append(dict(info, metric=metric, series=key, n_windows=len(windows), n=len(values),
                                         min=values.min(), median=values.median(), max=values.max()))
            for scenario, cutoff, block in [
                ("unfiltered", 0, windows),
                ("predicted_attack_ge_1pct", 0, windows[~windows.low_pred_attack]),
                *[("class_support", n, windows[windows.fewest_class_flows.ge(n)]) for n in SUPPORT],
            ]:
                common = block.dropna(subset=["actual", *METHODS])
                for method in METHODS:
                    n, mae, rho = measure(block.actual, block[method])
                    n_common, mae_common, rho_common = measure(common.actual, common[method])
                    if method == "bbse":
                        _, _, rho = measure(block.actual, block.bbse_rank)
                        _, _, rho_common = measure(common.actual, common.bbse_rank)
                    row = dict(info, metric=metric, method=method, n_windows=len(block),
                               n_truth_defined=int(block.actual.notna().sum()),
                               n_pred_defined=int(block[method].notna().sum()), n_paired=n, mae=mae, spearman=rho,
                               n_common=n_common, mae_common=mae_common, spearman_common=rho_common)
                    if scenario == "unfiltered":
                        performance.append(row)
                    elif scenario == "class_support":
                        sensitivity.append(dict(row, minimum_class_support=cutoff, n_before=len(windows)))
                    else:
                        filtered.append(dict(row, n_removed=len(windows) - len(block)))
                if scenario != "class_support":
                    for reference in METHODS[1:]:
                        paired = block.dropna(subset=["actual", "ridge_no_drift", reference])
                        ridge_mae = (paired.actual - paired.ridge_no_drift).abs().mean()
                        ref_mae = (paired.actual - paired[reference]).abs().mean()
                        comparisons.append(dict(info, metric=metric, scenario=scenario, comparison=reference,
                                                n_windows=len(block), n_paired=len(paired),
                                                ridge_mae=ridge_mae, comparison_mae=ref_mae,
                                                delta_mae=ridge_mae - ref_mae))
    for name, rows in (("distribution", distribution), ("metrics", performance),
                       ("ridge_paired", comparisons), ("support_sensitivity", sensitivity),
                       ("metrics_without_near_benign", filtered), ("near_all_benign_counts", low_counts),
                       ("support_threshold_counts", support_counts)):
        table(name, rows)


def verify_original_metrics(wide: pd.DataFrame, raw: pd.DataFrame) -> None:
    """Reconcile every published Recall/FPR summary row and preserve its pooled intervals."""
    keys = ["panel", "metric", "scope", "source", "target", "heldout_testbed", "estimator"]
    expected = read("step3_recall_fpr_summary.csv")
    from_raw = raw[raw.metric.isin(METRICS)].copy()
    records = []
    for info, block in groups(from_raw):
        if info["panel"] == "all_panels":
            continue
        for (metric, method), subset in block.groupby(["metric", "estimator"]):
            n, mae, _ = measure(subset.actual, subset.prediction)
            records.append(dict(info, metric=metric, estimator=method, n_windows=len(subset),
                                n_truth_defined=int(subset.actual.notna().sum()),
                                n_pred_defined=int(subset.prediction.notna().sum()), n_paired=n, mae=mae))
    calculated = pd.DataFrame(records)
    zero = expected.query("n_windows == 0").drop(columns="variant")
    calculated = pd.concat([calculated, zero], ignore_index=True)
    joined = expected.merge(calculated, on=keys, suffixes=("_archived", "_recomputed"),
                            validate="one_to_one")
    assert len(joined) == len(expected) == len(calculated)
    for field in ("n_windows", "n_truth_defined", "n_pred_defined", "n_paired", "mae"):
        np.testing.assert_allclose(joined[f"{field}_archived"], joined[f"{field}_recomputed"],
                                   atol=ATOL, equal_nan=True)
    table("published_metrics_check", joined)
    intervals = read("step4_paired_baselines.csv").query(
        "scope == 'pooled' and estimator == 'ridge_no_drift' and metric in @METRICS")
    table("original_ridge_intervals", intervals)
    keyed = wide[[*KEY, "metric", "actual"]].merge(raw, on=[*KEY, "metric"], validate="one_to_many")
    np.testing.assert_allclose(keyed.actual_x, keyed.actual_y, atol=ATOL, equal_nan=True)
    for name in ("tp", "fp", "fn", "tn"):
        counts = wide[[*KEY, "metric", name]].merge(raw, on=[*KEY, "metric"], validate="one_to_many")
        np.testing.assert_array_equal(counts[f"{name}_x"], counts[f"{name}_y"])


def bbse(base: pd.DataFrame) -> None:
    """Verify BBSE endpoint identity, clipping, and missing-value causes."""
    t = base.source_validation_attack_recall
    f = base.source_validation_fpr
    q = base.predicted_attack_fraction
    # Original EPSILON is frozen in submission/scripts/run_f1_estimator_comparison.py:33.
    epsilon = 1e-6
    p = ((q - f) / (t - f)).where((t - f).abs().gt(epsilon))
    archive = base.bbse_prevalence
    np.testing.assert_allclose(p.clip(0, 1), archive, atol=ATOL, rtol=0, equal_nan=True)
    calc = base[[*KEY, "heldout_testbed", "n_flows", "n_attack", "n_benign"]].assign(
        q=q, source_tpr=t, source_fpr=f, separation=t-f, prevalence_unclipped=p,
        prevalence_archived=archive,
        reason=np.select([t.isna() | f.isna(), p.isna(), archive.eq(0), archive.eq(1)],
                         ["source_rates_undefined", "singular_or_near_singular", "boundary_0", "boundary_1"],
                         default="interior"),
        outside_below=p.lt(-ATOL), outside_above=p.gt(1 + ATOL),
        near_boundary=(p.abs().le(ATOL) | (p - 1).abs().le(ATOL)),
        expected_tp=archive*t, expected_fp=(1-archive)*f,
        expected_fn=archive*(1-t), expected_tn=(1-archive)*(1-f),
        bbse_recall=base.bbse_attack_recall, bbse_fpr=base.bbse_fpr,
        actual_recall=base.true_attack_recall, actual_fpr=base.true_fpr,
    )
    np.testing.assert_allclose(base.bbse_attack_recall, t.where(archive.gt(0)), atol=ATOL, rtol=0, equal_nan=True)
    np.testing.assert_allclose(base.bbse_fpr, f.where(archive.lt(1)), atol=ATOL, rtol=0, equal_nan=True)
    table("bbse_windows", calc)
    rows = []
    for info, block in groups(calc):
        r, fpr = block.bbse_recall.notna(), block.bbse_fpr.notna()
        reasons = block.reason.value_counts()
        rows.append(dict(info, n_windows=len(block), prevalence_defined=int(block.prevalence_archived.notna().sum()),
                         recall_defined=int(r.sum()), fpr_defined=int(fpr.sum()), both_defined=int((r & fpr).sum()),
                         neither_defined=int((~r & ~fpr).sum()), recall_undefined=int((~r).sum()),
                         fpr_undefined=int((~fpr).sum()),
                         recall_paired=int((r & block.actual_recall.notna()).sum()),
                         fpr_paired=int((fpr & block.actual_fpr.notna()).sum()),
                         outside_below=int(block.outside_below.sum()), outside_above=int(block.outside_above.sum()),
                         near_boundary=int(block.near_boundary.sum()), fallback=0,
                         **{name: int(reasons.get(name, 0)) for name in
                            ("source_rates_undefined", "singular_or_near_singular", "boundary_0", "boundary_1", "interior")}))
    table("bbse_coverage", rows)
    chronological = calc.query("panel == 'chronological'")
    example = pd.concat([chronological.query("reason == 'interior'").head(1),
                         chronological.query("reason == 'boundary_0' and n_attack > 0 and outside_below").head(1)])
    assert len(example) == 2
    table("bbse_examples", example)


def folds(truth: pd.DataFrame, raw: pd.DataFrame) -> None:
    """Compare manifests, independently reconstruct fit row counts and check fold medians."""
    manifest = read("split_manifest.csv")
    document = json.loads((ORIGINAL / "split_manifest.json").read_text())
    cfg = json.loads((ORIGINAL / "config.json").read_text())
    assert not manifest.duplicated([*FOLD, "source", "target"]).any()
    dataset_bed = {ds: bed for bed, names in cfg["testbeds"].items() for ds in names}
    assert manifest.source.map(dataset_bed).eq(manifest.source_testbed).all()
    assert manifest.target.map(dataset_bed).eq(manifest.target_testbed).all()
    assert len(document) == manifest.groupby(FOLD).ngroups
    records = []
    for record in document:
        panel, bed = record["panel"], record["heldout_testbed"]
        group = manifest.query("panel == @panel and heldout_testbed == @bed")
        train = group.query("role == 'train'")
        test = group.query("role == 'test'")
        assert not bool((train.source_testbed.eq(bed) | train.target_testbed.eq(bed)).any())
        assert test.target_testbed.eq(bed).all()
        assert set(record["heldout_datasets"]) == set(cfg["testbeds"][bed])
        assert set(record["training_datasets"]) == set(dataset_bed) - set(record["heldout_datasets"])
        for name, subset in (("training_directions", train), ("test_directions", test)):
            assert set(record[name]) == set(subset.source + "->" + subset.target)
        fit_key = train[["source", "target", "observed_panel"]].rename(columns={"observed_panel": "panel"})
        fit_truth = truth.merge(fit_key, on=["source", "target", "panel"], validate="many_to_one")
        original_test = truth.query("panel == @panel").merge(test[["source", "target"]],
                                                              on=["source", "target"], validate="many_to_one")
        assert len(fit_truth) == train.n_windows.sum()
        assert len(original_test) == test.n_windows.sum()
        for metric in (*METRICS, "balanced_accuracy"):
            fit_labels = fit_truth[f"true_{metric}"].dropna()
            saved = raw.query("panel == @panel and heldout_testbed == @bed and metric == @metric")
            ridge = saved[saved.estimator.isin(RIDGES)]
            median = saved[saved.estimator.eq("fold_median")]
            assert len(median) == len(original_test) and len(ridge) == len(original_test) * len(RIDGES)
            assert set(map(tuple, median[KEY].to_numpy())) == set(map(tuple, original_test[KEY].to_numpy()))
            assert ridge.n_fit.eq(len(fit_labels)).all() and median.n_fit.eq(len(fit_labels)).all()
            np.testing.assert_allclose(median.prediction, fit_labels.median(), atol=ATOL, equal_nan=True)
            records.append(dict(panel=panel, heldout_testbed=bed, metric=metric,
                                n_train_directions=len(train), n_train_windows=len(fit_truth),
                                n_train_defined=len(fit_labels), n_test_directions=len(test),
                                n_test_windows=len(original_test), fold_median=fit_labels.median(),
                                heldout_train_directions=0))
    table("ridge_fold_checks", records)
    clip = raw[raw.estimator.isin(RIDGES)].assign(
        at_zero=lambda rows: rows.prediction.eq(0),
        at_one=lambda rows: rows.prediction.eq(1),
        defined=lambda rows: rows.prediction.notna(),
    )
    summary = clip.groupby([*FOLD, "metric", "estimator"], as_index=False).agg(
        n_windows=("prediction", "size"), n_defined=("defined", "sum"),
        n_at_zero=("at_zero", "sum"), n_at_one=("at_one", "sum"))
    summary["clip_count_lower_bound"] = 0
    summary["clip_count_upper_bound"] = summary.n_at_zero + summary.n_at_one
    summary["exact_clip_count"] = summary.clip_count_upper_bound.where(summary.clip_count_upper_bound.eq(0))
    table("ridge_clip_bounds", summary)
    table("ids_fitted_features", read("fitted_features.csv"))


def plot_scope(wide: pd.DataFrame, base: pd.DataFrame) -> None:
    """Generate boxplots, endpoint scatter and actual/predicted attack-fraction plots."""
    for panel, endpoints in wide.groupby("panel"):
        windows = base[base.panel.eq(panel)]
        for scope, columns in (("direction", ["heldout_testbed", "source", "target"]),
                               ("testbed", ["heldout_testbed"])):
            for metric in METRICS:
                blocks = list(endpoints[endpoints.metric.eq(metric)].groupby(columns))
                for kind in ("boxplot", "scatter"):
                    draw(blocks, panel, scope, kind, metric)
            draw(list(windows.groupby(columns)), panel, scope, "attack_fraction", "attack_fraction")


def plot_support_sensitivity() -> None:
    """Plot chronological MAE and remaining windows across support cutoffs."""
    pooled = pd.read_csv(TABLES / "support_sensitivity.csv").query(
        "scope == 'pooled' and panel == 'chronological'"
    )
    positions = range(len(SUPPORT))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for ax, metric, title in zip(axes, METRICS, ("Attack Recall", "FPR"), strict=True):
        results = pooled[pooled.metric.eq(metric)]
        for method in METHODS:
            series = results[results.method.eq(method)].sort_values("minimum_class_support")
            ax.plot(positions, series.mae, color=COLORS[method],
                    label=LABELS[method], marker="o", markersize=4,
                    linestyle="--" if method == "bbse" else "-")
        ax.set(title=title, xlabel="Minimum flows per class", ylabel="MAE", ylim=(0, 1))
        ax.set_xticks(positions, SUPPORT)
        ax.grid(axis="y", alpha=.25)
        counts = results[results.method.eq(METHODS[0])].sort_values("minimum_class_support")
        ax.secondary_xaxis("top").set_xticks(positions, [f"n={n}" for n in counts.n_windows])
    axes[1].legend(loc="upper right", fontsize=8, ncol=2)
    fig.suptitle("Chronological windows  /  Class-support sensitivity")
    fig.savefig(FIGURES / "support_sensitivity_chronological.png", dpi=145)
    plt.close(fig)


def draw(blocks: list, panel: str, scope: str, kind: str, metric: str) -> None:
    """Render one set of same-scale facet plots with readable labels."""
    facets = min(4, len(blocks))
    nrows = math.ceil(len(blocks) / facets)
    fig, axes = plt.subplots(nrows, facets, figsize=(facets * 3.05, nrows * 2.87 + 1.05), squeeze=False)
    axis_list = axes.ravel()
    for ax, (names, block) in zip(axis_list, blocks):
        if scope == "direction":
            bed, origin, target = names
            label = f"{SHORT[origin]} → {SHORT[target]}  |  {bed}"
        else:
            label = str(names[0] if isinstance(names, tuple) else names)
        if kind == "attack_fraction":
            ax.scatter(block.true_attack_fraction, block.predicted_attack_fraction,
                       c=np.where(block.low_pred_attack, "#c25317", "#1261a0"), s=17, alpha=.7)
            ax.axhline(PRED_ATTACK_LIMIT, color="#c25317", linewidth=.7, linestyle="--")
            n = len(block)
        elif kind == "boxplot":
            sets = [block.actual.dropna(), block.ridge_no_drift.dropna()]
            available = [(i, rows) for i, rows in enumerate(sets, 1) if len(rows)]
            if available:
                ax.boxplot([rows for _, rows in available], positions=[i for i, _ in available],
                           widths=.55, patch_artist=True, boxprops={"facecolor": "#cde2f3"},
                           medianprops={"color": "#1261a0"}, flierprops={"markersize": 2.5})
            ax.set_xlim(.5, 2.5)
            ax.set_xticks([1, 2], [f"Actual (n={len(sets[0])})", f"Ridge (n={len(sets[1])})"])
            n = len(block)
        else:
            markers = ("o", "^", "s", "x", "+", "1")
            for method, marker in zip(METHODS, markers):
                ax.scatter(block.actual, block[method], s=20, marker=marker, color=COLORS[method], alpha=.64)
            n = block.actual.notna().sum()
        if kind != "boxplot":
            ax.plot([0, 1], [0, 1], color="#929aa3", linewidth=.9, zorder=0)
            ax.set_xlim(-.035, 1.035)
            ax.set_xticks([0, .5, 1])
        ax.set_ylim(-.035, 1.035)
        ax.set_yticks([0, .5, 1])
        ax.set_title(f"{label}\n(n={n})", fontsize=9, fontweight="normal")
        ax.grid(axis="y", color="#e5ecf1", linewidth=.55)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
    for ax in axis_list[len(blocks):]:
        ax.set_axis_off()
    title = {"attack_recall": "Attack recall", "fpr": "False positive rate",
             "attack_fraction": "Attack fraction"}[metric]
    fig.suptitle(f"{title}  /  {panel.replace('_', ' ')}  /  by {scope}", fontsize=13, y=.985)
    bottom = .70 / fig.get_figheight()
    if kind == "scatter":
        handles = [Line2D([], [], linestyle="none", marker=marker, color=COLORS[method], label=LABELS[method])
                   for method, marker in zip(METHODS, ("o", "^", "s", "x", "+", "1"))]
        fig.legend(handles=handles, loc="lower center", ncol=min(6, facets * 3), fontsize=8,
                   frameon=False, bbox_to_anchor=(.5, .002))
        fig.supxlabel("Actual", y=.29 / fig.get_figheight(), fontsize=9)
        fig.supylabel("Estimate", x=.012, fontsize=9)
    elif kind == "attack_fraction":
        fig.supxlabel("True attack fraction", y=.12 / fig.get_figheight(), fontsize=9)
        fig.supylabel("Predicted attack fraction", x=.012, fontsize=9)
    fig.tight_layout(rect=(.04, bottom if kind == "scatter" else .08, .99, .94))
    fig.savefig(FIGURES / f"{kind}_{panel}_{scope}_{metric}.png", dpi=145)
    plt.close(fig)


def main() -> None:
    """Create auditable verification outputs without fitting or predicting with a model."""
    for directory in (TABLES, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
    submission()
    base, wide, truth, raw = evidence()
    LOGGER.info("Reconciled %d saved direction/windows", len(base))
    verify_original_metrics(wide, raw)
    folds(truth, raw)
    bbse(base)
    evaluations(wide)
    plot_scope(wide, base)
    plot_support_sensitivity()
    LOGGER.info("Verification tables and figures complete")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
