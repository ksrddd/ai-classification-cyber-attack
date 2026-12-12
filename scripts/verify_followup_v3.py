"""Verify augmented membership, threshold coverage, and follow-up deliverables."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_followup_v3 import key
from scripts.run_netflow_followup_v3 import BASE, BOT, INVENTORY, ORDER, OUT
from scripts.run_explanation_drift import TRAINING_SAMPLE
from src.config.constants import RANDOM_STATE


def main() -> None:
    """Check no training overlap, unchanged old predictions, and valid outcome handling."""
    pool=pd.read_csv(OUT/"bot_pool_audit.csv").iloc[0]
    member=pd.read_csv(OUT/"bot_mixed_membership.csv")
    groups=member.groupby("window_id").agg(n=("Label","size"),attack=("Label","sum"),
                                         distinct=("csv_row","nunique"))
    assert len(groups)==40 and groups.n.eq(2000).all() and groups.distinct.eq(2000).all()
    assert groups.groupby("attack").size().to_dict()=={100:10,400:10,1000:10,1600:10}
    expanded=member.query("origin=='additional_temporal_holdout'")
    n=int(pd.read_csv(INVENTORY).set_index("dataset").loc[BOT,"flow_rows"])
    sampled=np.random.default_rng(RANDOM_STATE).choice(n,TRAINING_SAMPLE,replace=False)
    assert expanded.Label.eq(0).all() and not expanded.csv_row.isin(sampled).any()
    assert expanded[ORDER].gt(pool.original_benign_train_max_ms).all()
    assert expanded[ORDER].ge(pool.raw_tail_cutoff_ms).all()

    outcomes=pd.read_csv(OUT/"bot_mixed_results.csv")
    assert len(outcomes)==120 and outcomes.groupby("source").size().eq(40).all()
    assert int(outcomes.true_balanced_accuracy.ge(.70).sum())==1
    meta=pd.read_csv(OUT/"augmented_fit_audit.csv")
    for (design,held),fit in meta.groupby(["design","held"]):
        assert not fit.source.map(lambda x:key(x,design)).eq(held).any()
        assert not fit.target.map(lambda x:key(x,design)).eq(held).any()

    pred=pd.read_csv(OUT/"mixed_alert_predictions.csv")
    main=pred.query("panel=='augmented_mixed' and design=='combined' and criterion=='ba_070' and signal=='MMD2'")
    assert len(main)==720 and main.bad.sum()==719 and main.cutoff.notna().sum()==480
    assert main.loc[~main.bad,"target"].eq(BOT).all()
    assert main.query("held==@BOT").cutoff.isna().all()
    assert pred.query("panel=='v3_mixed' and criterion=='ba_070'").bad.all()
    with_cut=pred[pred.cutoff.notna()]
    assert with_cut.n_positive_fit.gt(0).all() and with_cut.n_positive_fit.lt(with_cut.n_fit).all()
    all_new=pred.query("panel=='augmented_mixed' and design=='combined' and criterion=='ba_070' and signal=='raw_BA'")
    cic=pd.read_csv(BASE/"f1_window_analysis_v2/window_predictions.csv").query("family=='mixed'")
    nf=pd.read_csv(BASE/"netflow_experiment_v3/netflow_windows.csv").query("family=='mixed'")
    original=pd.concat([cic,nf],ignore_index=True)
    aligned=all_new.merge(original,on=["source","target","window_id"],validate="one_to_one")
    assert len(aligned)==600
    np.testing.assert_allclose(aligned.risk_score,-aligned.raw_balanced_accuracy,atol=1e-14,rtol=0)

    classes=pd.read_csv(OUT/"shap_class_followup.csv")
    assert len(classes)==420 and classes.groupby(["model","seed"]).size().eq(42).all()
    assert classes.source_shap_rows.le(classes.cap).all() and classes.target_shap_rows.le(classes.cap).all()
    assert len(pd.read_csv(OUT/"shared_class_calibrated.csv"))==80
    assert len(pd.read_csv(OUT/"prompt_checklist.csv"))==22


if __name__=="__main__":
    main()
