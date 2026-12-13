"""Evaluate locked estimators in order and compute paired cluster-bootstrap intervals."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_testbed_loto_v4 import BASELINE, BASE_METRICS, CFG, FOLD_MEDIAN, KEY, OUT, guard

RIDGE_CORE="ridge_no_drift"
RIDGE_DRIFT="ridge_with_drift"
RIDGES=(RIDGE_CORE,RIDGE_DRIFT)
MODELS=[*CFG["direct_estimators"],*CFG["baselines"],*RIDGES]
LAYOUTS={"direction":["source","target","heldout_testbed"],"heldout_testbed":["heldout_testbed"],"pooled":[]}


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, metric: str) -> list[pd.DataFrame]:
    """Predict test windows without receiving test outcomes or label-derived columns."""
    truth=f"true_{metric}"
    train=train.dropna(subset=[truth])
    core=[f"{method}_{metric}" if method!="pred_attack_rate" else method for method in CFG["ridge_core"]]
    estimates={m:test[f"{m}_{metric}"].to_numpy() for m in [*CFG["direct_estimators"],BASELINE]}
    estimates[FOLD_MEDIAN]=np.repeat(train[truth].median(),len(test))
    for method,features in ((RIDGE_CORE,core),(RIDGE_DRIFT,[*core,*CFG["drift_features"]])):
        if len(train):
            model=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),
                                StandardScaler(),Ridge(alpha=CFG["ridge_alpha"]))
            model.fit(train[features],train[truth])
            estimates[method]=np.clip(model.predict(test[features]),0,1)
        else:
            estimates[method]=np.full(len(test),np.nan)
    return [test[KEY].assign(metric=metric,estimator=m,variant="direct",prediction=p,
                             n_fit=len(train) if m in (*RIDGES,FOLD_MEDIAN) else 0)
            for m,p in estimates.items()]


def predict(blind: pd.DataFrame, outcomes: pd.DataFrame, manifest: pd.DataFrame, metrics: tuple[str,...]) -> pd.DataFrame:
    """Use explicit manifest membership to select fit windows and forecast every test window."""
    records=[]
    for (panel,held),fold in manifest.groupby(["panel","heldout_testbed"]):
        test=blind.merge(fold.query("role=='test'")[["source","target"]],on=["source","target"])
        test=test[test.panel.eq(panel)]
        if test.empty:
            continue
        selectors=fold.query("role=='train'")[["source","target","observed_panel"]].rename(columns={"observed_panel":"panel"})
        train=blind.merge(selectors,on=["source","target","panel"],validate="many_to_one").merge(
            outcomes,on=KEY,validate="one_to_one")
        for metric in metrics:
            for row in fit_predict(train,test,metric):
                records.append(row.assign(heldout_testbed=held))
    return pd.concat(records,ignore_index=True)


def scoring(pred: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Attach test outcomes only after forecasting and preserve all undefined rows."""
    clean=pred.merge(truth,on=KEY,validate="many_to_one")
    clean["actual"]=np.nan
    for metric in BASE_METRICS:
        mask=clean.metric.eq(metric)
        clean.loc[mask,"actual"]=clean.loc[mask,f"true_{metric}"]
    clean["absolute_error"]=(clean.actual-clean.prediction).abs()
    assert not clean.duplicated([*KEY,"heldout_testbed","metric","estimator","variant"]).any()
    assert clean.prediction.dropna().between(0,1).all()
    return clean


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Report MAE and coverage at every requested aggregation level."""
    output=[]
    for scope,groups in LAYOUTS.items():
        names=["panel","metric","estimator","variant",*groups]
        for keys,group in rows.groupby(names):
            output.append(dict(zip(names,keys,strict=True)) | dict(
                scope=scope,n_windows=len(group),n_truth_defined=group.actual.notna().sum(),
                n_pred_defined=group.prediction.notna().sum(),n_paired=group.absolute_error.notna().sum(),
                mae=group.absolute_error.mean()))
    result=pd.DataFrame(output)
    missing=rows.query("panel=='chronological'").empty
    if not missing:
        extras=[dict(panel="chronological",metric=m,estimator=e,variant=v,scope="heldout_testbed",
                     heldout_testbed="CIC17",n_windows=0,n_truth_defined=0,n_pred_defined=0,n_paired=0,mae=np.nan)
                for m,e,v in rows[["metric","estimator","variant"]].drop_duplicates().itertuples(index=False,name=None)]
        result=pd.concat([result,pd.DataFrame(extras)],ignore_index=True)
    return result


def cluster_interval(diff: pd.DataFrame, cluster: str | None) -> dict[str,float]:
    """Weight whole clusters equally and use a reproducible percentile interval."""
    if cluster=="direction":
        units=diff.groupby(["source","target"]).delta.mean().to_numpy()
    elif cluster=="heldout_testbed":
        units=diff.groupby("heldout_testbed").delta.mean().to_numpy()
    else:
        units=np.array([diff.delta.mean()]) if len(diff) else np.array([])
    low=high=np.nan
    if len(units)>1 and cluster:
        rng=np.random.default_rng(CFG["seed"])
        ids=rng.integers(len(units),size=(CFG["bootstrap_repetitions"],len(units)))
        alpha=(1-CFG["confidence_level"])/2
        low,high=np.quantile(units[ids].mean(axis=1),[alpha,1-alpha])
    return dict(cluster_unit=cluster or "none",n_clusters=len(units),
                delta_cluster_mean=units.mean() if len(units) else np.nan,ci_low=low,ci_high=high)


def paired(rows: pd.DataFrame, comparisons: list[tuple[str,str,str,str]]) -> pd.DataFrame:
    """Pair the same held-out windows and evaluate prespecified contrasts."""
    out=[]
    link=[*KEY,"heldout_testbed","metric"]
    for method,variant,reference,ref_variant in comparisons:
        lhs=rows.query("estimator==@method and variant==@variant")[link+["absolute_error"]]
        rhs=rows.query("estimator==@reference and variant==@ref_variant")[link+["absolute_error"]]
        data=lhs.merge(rhs,on=link,validate="one_to_one",suffixes=("_a","_b"))
        data["delta"]=data.absolute_error_a-data.absolute_error_b
        for scope,groups in LAYOUTS.items():
            names=["panel","metric",*groups]
            for keys,block in data.groupby(names):
                valid=block.dropna(subset=["delta"])
                record=dict(zip(names,keys,strict=True)) | dict(
                    estimator=method,variant=variant,comparison=reference,comparison_variant=ref_variant,
                    scope=scope,n_windows=len(block),n_paired=len(valid),mae_a=valid.absolute_error_a.mean(),
                    mae_b=valid.absolute_error_b.mean(),delta_window_mean=valid.delta.mean())
                out.append(record|cluster_interval(valid,CFG["cluster_by_scope"][scope]))
    return pd.DataFrame(out)


def main() -> None:
    """Follow the fixed sequence: endpoints, baselines, BA, then ablation."""
    guard()
    blind=pd.read_csv(OUT/"window_blind.csv")
    outcomes=pd.read_csv(OUT/"window_truth.csv")
    manifest=pd.read_csv(OUT/"split_manifest.csv")
    forecasts=predict(blind,outcomes,manifest,BASE_METRICS[:2])
    endpoints=scoring(forecasts,outcomes)
    summarize(endpoints).to_csv(OUT/"step3_recall_fpr_summary.csv",index=False)
    attempts=[(m,"direct",b,"direct") for m,b in product(MODELS,CFG["baselines"]) if m not in CFG["baselines"]]
    paired(endpoints,attempts).to_csv(OUT/"step4_paired_baselines.csv",index=False)

    ba=predict(blind,outcomes,manifest,("balanced_accuracy",))
    id_columns=[*KEY,"heldout_testbed","estimator"]
    direct=forecasts.pivot(index=id_columns,columns="metric",values="prediction").reset_index()
    direct["prediction"]=(direct.attack_recall+1-direct.fpr)/2
    derived=direct[id_columns+["prediction"]].assign(metric="balanced_accuracy",variant="derived",n_fit=np.nan)
    ba_scores=scoring(pd.concat([ba,derived],ignore_index=True),outcomes)
    summarize(ba_scores).to_csv(OUT/"step5_ba_summary.csv",index=False)
    paired(ba_scores,[(m,"derived",m,"direct") for m in MODELS]).to_csv(OUT/"step5_ba_paired.csv",index=False)

    all_rows=pd.concat([endpoints,ba_scores],ignore_index=True)
    dof=all_rows[all_rows.estimator.isin(RIDGES)]
    paired(dof,[(RIDGE_DRIFT,kind,RIDGE_CORE,kind) for kind in ("direct","derived")]).to_csv(
        OUT/"step6_drift_ablation.csv",index=False)
    all_rows.to_csv(OUT/"raw_window_predictions.csv",index=False)


if __name__=="__main__":
    main()
