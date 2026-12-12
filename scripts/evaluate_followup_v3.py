"""Compare augmented mixed-window performance and fold-local alert criteria."""
from pathlib import Path
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_crossdataset_v3 import BASE, DATASETS, ID, RISK, binary_stats, lineage, threshold
from scripts.evaluate_crossdataset_windows_v2 import METRICS, build_fold, metrics_for_estimates
from scripts.run_cic_multiclass_v3 import soft_multiclass
from scripts.run_explanation_drift import Source, predict_probabilities
from scripts.run_f1_estimator_comparison import logit_feature
from scripts.run_netflow_followup_v3 import BOT, OUT, WORK
from src.config.constants import RANDOM_STATE

CRITERIA={
    "ba_070":("true_balanced_accuracy",.70),
    "ba_050":("true_balanced_accuracy",.50),
    "recall_050":("true_attack_recall",.50),
}
DESIGNS=("netflow","combined","combined_both_lineages")
UNSW={"cic_unsw_nb15","NF-UNSW-NB15-v3"}


def key(dataset: str, design: str) -> str:
    """Resolve the source or target grouping for one holdout design."""
    if design=="netflow":
        return dataset
    if design=="combined_both_lineages" and dataset in UNSW:
        return "UNSW lineage"
    return lineage(dataset)


def forecasts(full: pd.DataFrame) -> None:
    """Score Ridge, direct estimators and matched constant-0.5 comparisons."""
    results=[]
    direct=[]
    for design in DESIGNS:
        frame=full[full.source.isin(DATASETS)] if design=="netflow" else full
        sk=frame.source.map(lambda s:key(s,design))
        tk=frame.target.map(lambda s:key(s,design))
        for held in sorted(tk.unique()):
            fit=frame[sk.ne(held)&tk.ne(held)]
            test=frame[tk.eq(held)]
            assert not fit.empty and not test.empty
            direct.extend(dict(design=design,held=held,source=a,target=b,n=len(part))
                          for (a,b),part in fit.groupby(["source","target"]))
            for metric in METRICS:
                row=build_fold(fit,test,metric).assign(design=design,held=held)
                median=test[ID].assign(metric=metric,estimator="fold_median",truth=test[f"true_{metric}"],
                                       prediction=fit[f"true_{metric}"].median(),design=design,held=held,n_fit=len(fit))
                results.append(pd.concat([row,median],ignore_index=True))
    pred=pd.concat(results,ignore_index=True)
    pd.DataFrame(direct).to_csv(OUT/"augmented_fit_audit.csv",index=False)
    pred.to_csv(OUT/"augmented_predictions.csv",index=False)
    records=[]
    for scope, fields in (("direction",["source","target"]),("fold",["held"]),("pooled",[])):
        fields=["design","metric","estimator",*fields]
        for values,group in pred.groupby(fields):
            records.append(dict(zip(fields,values,strict=True))|dict(scope=scope)|
                           metrics_for_estimates(group.truth,group.prediction))
    pd.DataFrame(records).to_csv(OUT/"augmented_metrics.csv",index=False)
    f1=pred.query("metric=='macro_f1'").assign(err=lambda x:(x.truth-x.prediction).abs())
    comparator=f1.query("estimator=='const05'").set_index(["design",*ID]).err
    f1["err_05"]=f1.set_index(["design",*ID]).index.map(comparator).where(f1.err.notna())
    win=f1.groupby(["design","source","target","estimator"]).agg(
        n=("err","count"),mae=("err","mean"),mae_05=("err_05","mean")).reset_index()
    err=win.mae-win.mae_05
    win["comparison"]=np.select([err.lt(-1e-12),err.gt(1e-12),err.abs().le(1e-12)],
                                ["win","loss","tie"],default="NA")
    win.to_csv(OUT/"mixed_by_direction_vs_05.csv",index=False)


def alerts(original: pd.DataFrame, extended: pd.DataFrame) -> None:
    """Keep the original criterion and evaluate two predetermined secondary endpoints."""
    records=[]
    for panel,combined in (("v3_mixed",original),("augmented_mixed",extended)):
        for design in DESIGNS:
            frame=combined[combined.source.isin(DATASETS)] if design=="netflow" else combined
            sk=frame.source.map(lambda s:key(s,design))
            tk=frame.target.map(lambda s:key(s,design))
            for held in sorted(tk.unique()):
                fit=frame[sk.ne(held)&tk.ne(held)]
                test=frame[tk.eq(held)]
                for criterion,(actual,limit) in CRITERIA.items():
                    for label,(predict,sign) in RISK.items():
                        tr=fit[[actual,predict]].dropna()
                        te=test.dropna(subset=[actual,predict])
                        cut=threshold(tr[actual].lt(limit),sign*tr[predict])
                        score=sign*te[predict]
                        rows=te[ID].assign(bad=te[actual].lt(limit),risk_score=score,signal=label,
                                           cutoff=cut, alert=score.ge(cut) if np.isfinite(cut) else np.nan,
                                           panel=panel,design=design,held=held,criterion=criterion,
                                           n_fit=len(tr),n_positive_fit=tr[actual].lt(limit).sum())
                        records.append(rows)
    frame=pd.concat(records,ignore_index=True)
    frame.to_csv(OUT/"mixed_alert_predictions.csv",index=False)
    checks=[]
    for scope, add in (("pooled",[]),("fold",["held"]),("direction",["source","target"])):
        fields=["panel","design","criterion","signal",*add]
        for ids,part in frame.groupby(fields):
            checks.append(dict(zip(fields,ids,strict=True)) | {"scope":scope} | binary_stats(part))
    metrics=pd.DataFrame(checks)
    metrics.to_csv(OUT/"mixed_alert_metrics.csv",index=False)
    sample=metrics.query("panel=='augmented_mixed' and design=='combined' and scope=='pooled'")
    fig,axes=plt.subplots(1,3,figsize=(12,4.2),layout="constrained",sharey=True)
    for axis, (criteria,part) in zip(axes,sample.groupby("criterion"),strict=True):
        part=part.sort_values("signal")
        axis.barh(part.signal,part.auroc,color="#217079")
        axis.set(xlim=(0,1),title=criteria,xlabel="Held-out pooled AUROC")
        axis.axvline(.5,color="#65767a",linewidth=.6)
        if part.auroc.isna().all():
            axis.text(.5,.55,"Undefined",transform=axis.transAxes,ha="center")
    fig.savefig(OUT/"mixed_alert_auroc.png",dpi=160)


def multiclass() -> None:
    """Add source-only one-versus-rest sigmoid to the same archived test windows."""
    data=pd.read_csv(BASE/"archive_audit_v3/shared_class_windows.csv")
    membership=pd.read_csv(BASE/"f1_window_analysis_v2/mixed_membership.csv")
    table=[]
    for (a,b),rows in data.groupby(["source","target"]):
        def load(member: str):
            return joblib.load(BASE/f"_drift_seed_cache/{member}.joblib",mmap_mode="r")
        sa,sb=load(a),load(b)
        model=joblib.load(BASE/f"class_drift_all_models_v1/checkpoints/lightgbm_{RANDOM_STATE}/{a}.joblib")
        source=Source(model,sa["preprocessor"],sa["test"],sa["y_test"],sa["features"])
        probability=predict_probabilities(source,source.preprocessor.transform(source.x))
        target=predict_probabilities(source,source.preprocessor.transform(sb["test"]))
        calibrated=[]
        for i in range(target.shape[1]):
            clf=LogisticRegression(random_state=RANDOM_STATE)
            clf.fit(logit_feature(probability[:,i]),source.y==i)
            calibrated.append(clf.predict_proba(logit_feature(target[:,i]))[:,1])
        calibrated=np.array(calibrated).T
        calibrated/=calibrated.sum(1,keepdims=True)
        ids_by_window=membership[membership.target.eq(b)].groupby("window_id").test_index.agg(list)
        values=[]
        for r in rows.itertuples():
            ids=ids_by_window.loc[r.window_id]
            values.append(soft_multiclass(calibrated[ids],target[ids].argmax(1)))
        block=rows.assign(multiclass_sigmoid=values)
        table.append(block)
    result=pd.concat(table,ignore_index=True)
    result.to_csv(OUT/"shared_class_calibrated.csv",index=False)
    summary=[]
    for (a,b),block in result.groupby(["source","target"]):
        for name in ("multiclass_raw","multiclass_sigmoid","multiclass_baseline"):
            summary.append(dict(source=a,target=b,method=name,
                                **metrics_for_estimates(block.multiclass_actual,block[name])))
    pd.DataFrame(summary).to_csv(OUT/"shared_class_calibrated_metrics.csv",index=False)


def main() -> None:
    """Join only genuinely new NF-BoT target windows to the archived mixed panel."""
    old_nf=pd.read_csv(BASE/"netflow_experiment_v3/netflow_windows.csv").query("family=='mixed'")
    cic=pd.read_csv(BASE/"f1_window_analysis_v2/window_predictions.csv").query("family=='mixed'")
    old=pd.concat([cic,old_nf],ignore_index=True)
    bot=pd.concat([pd.read_csv(WORK/f"{name}.bot.csv") for name in DATASETS if name!=BOT],ignore_index=True)
    assert len(old)==600 and len(bot)==120 and not old.target.eq(BOT).any()
    assert bot.groupby(["source","target","n_attack"]).size().eq(10).all()
    new=pd.concat([old,bot],ignore_index=True)
    assert not new.duplicated(ID).any() and new.groupby(["source","target"]).size().eq(40).all()
    bot.to_csv(OUT/"bot_mixed_results.csv",index=False)
    forecasts(new)
    alerts(old,new)
    multiclass()

if __name__=="__main__":
    main()
