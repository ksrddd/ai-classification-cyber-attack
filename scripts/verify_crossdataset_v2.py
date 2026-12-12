"""Verify cross-dataset v2 output counts, fold isolation, and archived correlations."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parents[1] / "results/crossdataset"


def main() -> None:
    """Check delivered artifacts without fitting any estimator."""
    audit_dir = BASE / "window_audit_v2"
    window_dir = BASE / "f1_window_analysis_v2"
    class_dir = BASE / "class_drift_inference_v2"

    audit = pd.read_csv(audit_dir / "windows.csv")
    keys = ["source", "target", "window_id"]
    assert len(audit) == 160 and not audit.duplicated(keys).any()
    assert audit.drop_duplicates(["target", "window_id"]).groupby("target").size().to_dict() == {
        "cic_unsw_nb15": 8, "ids2017": 32, "ids2018": 40,
    }
    assert audit.n_attack.eq(0).sum() == 44 and audit.n_benign.eq(0).sum() == 0
    assert audit.domain_auc.notna().sum() == 88

    members = pd.read_csv(window_dir / "mixed_membership.csv")
    sizes = members.groupby(["target", "window_id"]).agg(
        rows=("test_index", "size"), unique=("test_index", "nunique"), attack=("is_attack", "sum"),
    )
    assert len(sizes) == 120 and sizes.rows.eq(2000).all() and sizes.unique.eq(2000).all()
    assert sizes.groupby(["target", "attack"]).size().eq(10).all()
    assert set(sizes.attack) == {100, 400, 1000, 1600}
    test_sizes = members.target.map({"ids2017": 90_000, "ids2018": 89_997, "cic_unsw_nb15": 90_001})
    assert members.test_index.ge(0).all() and members.test_index.lt(test_sizes).all()

    rows = pd.read_csv(window_dir / "window_predictions.csv")
    assert rows.groupby("family").size().to_dict() == {"legacy": 160, "mixed": 240}
    scored = rows.query("family == 'mixed'")
    assert scored.groupby(["source", "target"]).size().eq(40).all()
    assert scored.groupby(["target", "window_id"]).size().eq(2).all()
    aligned = scored.join(sizes, on=["target", "window_id"], validate="many_to_one")
    assert aligned.n_attack.eq(aligned.attack).all() and aligned.n_flows.eq(aligned.rows).all()
    assert rows[["domain_auc", "mmd2", "mean_conf", "atc", "shap_rank_dist", "shap_top10_dist"]].notna().all().all()
    old = rows.query("family == 'legacy'").merge(audit, on=keys, validate="one_to_one")
    for name in ("n_attack", "n_benign"):
        np.testing.assert_array_equal(old[f"{name}_x"], old[f"{name}_y"])
    exact = old.query("source != 'cic_unsw_nb15'")
    for name in ("true_macro_f1", "pred_attack_rate"):
        np.testing.assert_allclose(exact[f"{name}_x"], exact[f"{name}_y"], atol=1e-12, rtol=0)
    for name in ("attack_recall", "fpr", "balanced_accuracy"):
        np.testing.assert_allclose(exact[f"true_{name}"], exact[name], atol=1e-12, rtol=0)
    comparison = pd.read_csv(window_dir / "legacy_reproduction.csv")
    for (source, target), direction in old.groupby(["source", "target"]):
        delta = (direction.true_macro_f1_x - direction.true_macro_f1_y).abs()
        saved = comparison.query("source == @source and target == @target and field_v2 == 'true_macro_f1_v2'")
        assert len(saved) == 1
        assert int(saved.n_different_at_1e_12.iloc[0]) == delta.gt(1e-12).sum()
        np.testing.assert_allclose(saved.max_abs_difference, [delta.max()], atol=1e-12, rtol=0)

    folds = pd.read_csv(window_dir / "dataset_holdout_folds.csv")
    fit = folds.query("role == 'fit'")
    assert set(folds.held_out_dataset) == {"ids2017", "ids2018", "cic_unsw_nb15"}
    assert fit.source.ne(fit.held_out_dataset).all() and fit.target.ne(fit.held_out_dataset).all()
    preds = pd.read_csv(window_dir / "dataset_holdout_predictions.csv")
    assert preds.target.eq(preds.held_out_dataset).all()
    assert set(preds.metric) == {"macro_f1", "attack_recall", "fpr", "balanced_accuracy"}
    assert preds.prediction.dropna().between(0, 1).all()
    assert preds.query("family == 'legacy'").groupby("metric").size().min() >= 16 * 116
    assert preds.query("family == 'mixed'").groupby("metric").size().min() >= 16 * 240
    ridge = preds[preds.estimator.str.startswith("ridge_")]
    assert ridge.standardize.all() and ridge.clipped.all()
    counts = fit.groupby(["family", "held_out_dataset"]).n.sum()
    joined = ridge.join(counts.rename("expected_n_fit"), on=["family", "held_out_dataset"])
    assert joined.n_fit.eq(joined.expected_n_fit).all()

    tests = pd.read_csv(class_dir / "spearman_inference.csv")
    assert len(tests) == 340 and tests.permutations_planned.eq(10_000).all()
    pooled = tests.query("aggregation == 'pooled'")
    assert pooled.n_rows.to_list() == [490, 490, 356, 356] and pooled.bootstrap_planned.eq(10_000).all()
    v1 = pd.read_csv(BASE / "class_drift_all_models_v1/correlations.csv").query("scope == 'all'")
    archived = tests.query("scope == 'full' and aggregation == 'model_direction_seed'").merge(
        v1, on=["model", "seed", "source", "target", "signal"], validate="one_to_one",
    )
    assert len(archived) == 140
    np.testing.assert_allclose(archived.rho, archived.spearman, atol=1e-14, rtol=0)

    plots = [audit_dir / "attack_prevalence.png", audit_dir / "true_macro_f1.png",
             class_dir / "rank_recall_intervals.png", window_dir / "mae_by_target.png",
             window_dir / "spearman_by_target.png"]
    for path in plots:
        with Image.open(path) as png:
            assert png.size[0] >= 1000
            png.verify()


if __name__ == "__main__":
    main()
