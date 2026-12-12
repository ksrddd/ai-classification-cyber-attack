"""Evaluate within-schema and cross-schema meta-models with lineage-safe folds."""
from pathlib import Path
import re
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.audit_crossdataset_v3 import rho
from scripts.evaluate_crossdataset_windows_v2 import build_fold, metrics_for_estimates, METRICS
from scripts.run_netflow_v3 import BASE, DATASETS, OUT

ID = ["source","target","family","window_id"]
RISK = {
    "AUC": ("domain_auc", 1), "MMD2": ("mmd2", 1), "ATC": ("atc", -1),
    "confidence": ("mean_conf", -1), "SHAP_rank": ("shap_rank_dist", 1),
    "SHAP_top10": ("shap_top10_dist", 1), "raw_BA": ("raw_balanced_accuracy",-1),
    "sigmoid_BA": ("sigmoid_balanced_accuracy",-1), "BBSE_BA": ("bbse_balanced_accuracy",-1),
    "raw_F1": ("raw_macro_f1",-1), "sigmoid_F1": ("sigmoid_macro_f1",-1),
    "BBSE_F1": ("bbse_macro_f1",-1),
}
RETRAIN_BA = .70
LINEAGE_2018 = {"ids2018","NF-CSE-CIC-IDS2018-v3"}


def lineage(name: str) -> str:
    """Combine the two encodings of CICIDS2018 for the held-out fold."""
    return "CICIDS2018 lineage" if name in LINEAGE_2018 else name


def threshold(y: pd.Series, s: pd.Series) -> float:
    """Choose the largest finite cutoff maximizing training Youden J."""
    if y.nunique()<2:
        return np.nan
    fpr,tpr,levels=roc_curve(y,s,drop_intermediate=False)
    finite=np.isfinite(levels)
    return float(levels[finite][np.argmax((tpr-fpr)[finite])])


def trigger(fit: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Calibrate score cutoffs on the fitting side and retain independent test decisions."""
    decisions=[]
    for signal,(column,sign) in RISK.items():
        train=fit[["true_balanced_accuracy",column]].dropna()
        cut=threshold(train.true_balanced_accuracy.lt(RETRAIN_BA),sign*train[column])
        mask=test[column].notna()
        scored=test.loc[mask,ID].copy()
        scored["bad"]=test.loc[mask,"true_balanced_accuracy"].lt(RETRAIN_BA)
        scored["risk_score"]=sign*test.loc[mask,column]
        scored["signal"]=signal
        scored["cutoff"]=cut
        scored["alert"]=scored.risk_score.ge(cut) if np.isfinite(cut) else np.nan
        decisions.append(scored)
    return pd.concat(decisions,ignore_index=True)


def binary_stats(group: pd.DataFrame) -> dict[str,float]:
    """Evaluate a single signal over the specified held-out population."""
    y=group.bad
    decision=group.dropna(subset=["alert"])
    return dict(n=len(group), n_positive=y.sum(), n_threshold_defined=len(decision),
                auroc=roc_auc_score(y,group.risk_score) if y.nunique()==2 else np.nan,
                precision=precision_score(decision.bad,decision.alert.astype(bool),zero_division=0)
                if len(decision) else np.nan,
                recall=recall_score(decision.bad,decision.alert.astype(bool),zero_division=0)
                if len(decision) else np.nan)


def predictions(frame: pd.DataFrame) -> None:
    """Produce predictions, metrics, and alert evaluation across fold designs."""
    fits, forecasts, alerts = [], [], []
    for design, data in (("netflow",frame[frame.source.isin(DATASETS)]),("combined",frame)):
        for family, full in data.groupby("family"):
            part=full.query("n_attack > 0 and n_benign > 0").copy()
            key=part.target if design=="netflow" else part.target.map(lineage)
            from_key=part.source if design=="netflow" else part.source.map(lineage)
            for held in sorted(key.unique()):
                fit=part[key.ne(held)&from_key.ne(held)]
                test=part[key.eq(held)]
                assert not fit.empty and not test.empty
                for (src,dst),rows in part.groupby(["source","target"]):
                    role="test" if ((dst if design=="netflow" else lineage(dst))==held) else (
                        "excluded" if (src if design=="netflow" else lineage(src))==held else "fit")
                    fits.append(dict(design=design,family=family,held=held,source=src,target=dst,role=role,n=len(rows)))
                for metric in METRICS:
                    forecasts.append(build_fold(fit,test,metric).assign(design=design,held=held))
                    forecasts.append(test[ID].assign(metric=metric,estimator="fold_median",
                        truth=test[f"true_{metric}"],prediction=fit[f"true_{metric}"].median(),
                        design=design,held=held,standardize=False,clipped=False,n_fit=len(fit)))
                alerts.append(trigger(fit,test).assign(design=design,family=family,held=held))
    forecasts=pd.concat(forecasts,ignore_index=True)
    pd.DataFrame(fits).to_csv(OUT/"fold_audit.csv",index=False)
    forecasts.to_csv(OUT/"holdout_predictions.csv",index=False)
    results=[]
    for scope, fields in (("direction",["source","target"]),("fold",["held"]),("pooled",[])):
        cols=["design","family","metric","estimator",*fields]
        for keys,part in forecasts.groupby(cols):
            results.append(dict(zip(cols,keys,strict=True)) | {"scope":scope} |
                           metrics_for_estimates(part.truth,part.prediction))
    pd.DataFrame(results).to_csv(OUT/"holdout_metrics.csv",index=False)

    f1=forecasts.query("metric=='macro_f1'").copy()
    f1["error"]=(f1.truth-f1.prediction).abs()
    compare=["design",*ID]
    baseline=f1.query("estimator=='const05'").set_index(compare).error
    f1["error_05"]=f1.set_index(compare).index.map(baseline)
    f1.loc[f1.error.isna(),"error_05"]=np.nan
    vs=f1.groupby(["design","family","source","target","estimator"]).agg(
        n=("error","count"),mae=("error","mean"),mae_05=("error_05","mean"),
    ).reset_index()
    delta=vs.mae-vs.mae_05
    vs["comparison"]=np.select([delta.lt(-1e-12),delta.gt(1e-12),delta.abs().le(1e-12)],
                               ["win","loss","tie"],default="NA")
    vs.to_csv(OUT/"by_direction_vs_05.csv",index=False)

    alerts=pd.concat(alerts,ignore_index=True)
    alerts.to_csv(OUT/"alert_predictions.csv",index=False)
    results=[]
    for scope,fields in (("fold",["held"]),("direction",["source","target"]),("pooled",[])):
        cols=["design","family","signal",*fields]
        for keys,part in alerts.groupby(cols):
            results.append(dict(zip(cols,keys,strict=True)) | {"scope":scope} | binary_stats(part))
    pd.DataFrame(results).to_csv(OUT/"alert_metrics.csv",index=False)


def descriptive(frame: pd.DataFrame) -> None:
    """Summarize all scored windows and show directional AUC differences."""
    summaries=[]
    for (family,source,target),data in frame.groupby(["family","source","target"]):
        for scope,part in (("all",data),("both_classes",data.query("n_attack>0 and n_benign>0"))):
            for metric in METRICS:
                for method in ("raw","sigmoid","bbse","baseline"):
                    values=metrics_for_estimates(part[f"true_{metric}"],part[f"{method}_{metric}"])
                    summaries.append(dict(family=family,source=source,target=target,scope=scope,metric=metric,
                                          estimator=method,**values))
            values=metrics_for_estimates(part.true_macro_f1,part.const05_macro_f1)
            summaries.append(dict(family=family,source=source,target=target,scope=scope,metric="macro_f1",
                                  estimator="const05",**values))
    pd.DataFrame(summaries).to_csv(OUT/"direct_metrics_all_windows.csv",index=False)
    groups=[]
    signals=[]
    for (family,source,target), part in frame.groupby(["family","source","target"]):
        pure=(part.n_attack.eq(0)|part.n_benign.eq(0)).sum()
        groups.append(dict(family=family,source=source,target=target,n=len(part),one_class=pure,
                           low=part.attack_prevalence.lt(.05).sum(),high=part.attack_prevalence.gt(.95).sum(),
                           min_prevalence=part.attack_prevalence.min(),max_prevalence=part.attack_prevalence.max()))
        signals.append(dict(family=family,source=source,target=target,n=len(part),
                            auc_min=part.domain_auc.min(),auc_median=part.domain_auc.median(),
                            auc_max=part.domain_auc.max(),conf_rho=rho(part.mean_conf,part.true_macro_f1),
                            atc_rho=rho(part.atc,part.true_macro_f1)))
    pd.DataFrame(groups).to_csv(OUT/"window_audit.csv",index=False)
    signal=pd.DataFrame(signals)
    signal.to_csv(OUT/"direction_signals.csv",index=False)
    names={**dict(zip(DATASETS,["NF-BoT","NF-2018","NF-ToN","NF-UNSW"],strict=True)),
           "ids2017":"CIC-2017","ids2018":"CIC-2018","cic_unsw_nb15":"CIC-UNSW"}
    fig,axes=plt.subplots(1,2,figsize=(11,6),layout="constrained",sharey=True)
    for axis, (family, subset) in zip(axes,signal.groupby("family"),strict=True):
        y=np.arange(len(subset))
        axis.hlines(y,subset.auc_min,subset.auc_max,color="#769da8")
        axis.scatter(subset.auc_median,y,color="#195b63",s=14,zorder=2)
        axis.set(yticks=y,yticklabels=[f"{names[a]} → {names[b]}" for a,b in
                                     subset[["source","target"]].itertuples(index=False,name=None)],
                 xlim=(.49,1.01),title=family,xlabel="Domain AUC · min–median–max")
        axis.invert_yaxis() if not axis.yaxis_inverted() else None
    fig.savefig(OUT/"domain_auc.png",dpi=160)
    plt.close(fig)

    for name,value in (("mae","MAE"),("spearman","Spearman rho")):
        data = pd.read_csv(OUT/"holdout_metrics.csv").query(
            "design=='combined' and scope=='pooled' and metric=='macro_f1'")
        methods = ["const05","baseline","raw","sigmoid","bbse","ridge_core","ridge_broad"]
        fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout="constrained",sharey=True)
        for axis,(family,part) in zip(axes,data.groupby("family"),strict=True):
            scores=part.set_index("estimator").reindex(methods)[name]
            axis.barh(methods,scores,color="#286b76")
            if name=="spearman":
                axis.text(0.02,0,"undefined",fontsize=9,va="center")
            axis.set(title=family,xlabel=value)
        fig.savefig(OUT/f"pooled_f1_{name}.png",dpi=160)
        plt.close(fig)


def main() -> None:
    """Combine exactly the six archived and twelve newly scored directions."""
    nf=pd.read_csv(OUT/"netflow_windows.csv")
    cic=pd.read_csv(BASE/"f1_window_analysis_v2/window_predictions.csv")
    frame=pd.concat([cic,nf],ignore_index=True)
    assert frame.groupby(["source","target"]).ngroups==18
    assert not frame.duplicated(ID).any()
    predictions(frame)
    descriptive(frame)
    stage=Path("tmp/netflow-v3")
    rows=[]
    for path in sorted(stage.glob("*.time")):
        info=path.read_text()
        elapsed=re.search(r"m:ss\): ([\d:.]+)",info)[1]
        rss=int(re.search(r"resident set size \(kbytes\): (\d+)",info)[1])
        status=int(re.search(r"Exit status: (\d+)",info)[1])
        assert status==0
        rows.append(dict(task=path.stem,elapsed=elapsed,peak_rss_kib=rss,status=status))
    assert len(rows)==16
    pd.DataFrame(rows).to_csv(OUT/"resources.csv",index=False)

if __name__=="__main__":
    main()
