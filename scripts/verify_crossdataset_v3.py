"""Check the v3 evidence against its frozen design and reported deviations."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_netflow_v3 import BASE, OUT


def main() -> None:
    """Verify window geometry, lineage isolation and reported sample sizes."""
    windows=pd.read_csv(OUT/"netflow_windows.csv")
    assert windows.groupby("family").size().to_dict()=={"legacy":48,"mixed":360}
    assert windows.query("family=='legacy'").groupby(["source","target"]).size().eq(4).all()
    assert windows.query("family=='mixed'").groupby(["source","target","n_attack"]).size().eq(10).all()
    assert windows.n_flows.eq(2000).all()
    assert windows.groupby(["target","window_id"]).n_attack.nunique().eq(1).all()
    signals=["domain_auc","mmd2","atc","mean_conf","shap_rank_dist","shap_top10_dist"]
    assert windows[signals].notna().all().all()
    members=pd.read_csv(OUT/"window_membership.csv")
    sizes=members.groupby(["dataset","family","window_id"]).agg(
        n=("csv_row","size"),distinct=("csv_row","nunique"),n_attack=("is_attack","sum"))
    assert len(sizes)==136 and sizes.n.eq(2000).all() and sizes.distinct.eq(2000).all()
    check=windows.merge(sizes.reset_index(),left_on=["target","family","window_id"],
                        right_on=["dataset","family","window_id"],validate="many_to_one")
    assert len(check)==len(windows) and check.n_attack_x.eq(check.n_attack_y).all()
    assert not windows.query("family=='mixed'").target.eq("NF-BoT-IoT-v3").any()

    folds=pd.read_csv(OUT/"fold_audit.csv")
    linked={"ids2018","NF-CSE-CIC-IDS2018-v3"}
    fold=folds.query("design=='combined' and held=='CICIDS2018 lineage'")
    fit=fold.query("role=='fit'")
    assert not fit.source.isin(linked).any() and not fit.target.isin(linked).any()
    assert set(fold.query("role=='test'").target)==linked
    p=pd.read_csv(OUT/"holdout_predictions.csv")
    assert p.prediction.dropna().between(0,1).all()
    a=pd.read_csv(OUT/"alert_predictions.csv").query(
        "design=='combined' and family=='mixed' and signal=='raw_BA'")
    assert a.bad.all() and a.cutoff.isna().all() and len(a)==600

    j=pd.read_csv(BASE/"archive_audit_v3/class_inference.csv").query("model=='pooled'")
    assert j.groupby("scope").n_rows.first().to_dict()=={"exclude_zero_both":356,"full":490}
    assert j.n_bootstrap_defined.eq(10_000).all()
    assert set(j.signal)=={"shap_spearman","jaccard_5","jaccard_10","jaccard_20"}
    assert pd.read_csv(OUT/"resources.csv").status.eq(0).all()


if __name__=="__main__":
    main()
