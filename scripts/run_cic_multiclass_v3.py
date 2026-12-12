"""Compare binary and shared-class estimators on the archived mixed CIC windows."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.audit_crossdataset_v3 import BASE, OUT, WINDOW
from scripts.evaluate_crossdataset_windows_v2 import metrics_for_estimates
from scripts.run_explanation_drift import Source, predict_probabilities
from src.config.constants import RANDOM_STATE


def soft_multiclass(prob: np.ndarray, choice: np.ndarray) -> float:
    """Return fixed-label Macro-F1 from expected confusion counts for each class."""
    chosen=np.eye(prob.shape[1])[choice]
    cell=chosen.T @ prob
    denom=cell.sum(axis=0)+cell.sum(axis=1)
    return float(np.divide(2*cell.diagonal(),denom,out=np.zeros_like(denom),where=denom>0).mean())


def main() -> None:
    """Score shared-class windows and summarize the sampled daily CIC legacy coverage."""
    cache={name:joblib.load(BASE/f"_drift_seed_cache/{name}.joblib",mmap_mode="r")
           for name in ("ids2017","ids2018")}
    members=pd.read_csv(WINDOW/"mixed_membership.csv")
    legacy=pd.read_csv(BASE/"window_audit_v2/windows.csv")
    legacy["capture"]=legacy.window_id.str.rsplit("#",n=1).str[0]
    legacy["day"]=legacy.capture
    mask=legacy.target.eq("ids2017")
    legacy.loc[mask,"day"]=legacy.loc[mask,"capture"].str.split("-",n=1).str[0]
    labels=legacy.drop_duplicates(["target","window_id"]).groupby(["target","day"]).agg(
        windows=("window_id","size"),n=("n_flows","sum"),attack=("n_attack","sum"))
    labels["prevalence"]=labels.attack/labels.n
    labels.reset_index().to_csv(OUT/"cic_daily_audit.csv",index=False)

    rows=[]
    binary=pd.read_csv(WINDOW/"window_predictions.csv").query("family=='mixed'")
    for a,b in (("ids2017","ids2018"),("ids2018","ids2017")):
        checkpoint=BASE/f"class_drift_all_models_v1/checkpoints/lightgbm_{RANDOM_STATE}/{a}.joblib"
        model=joblib.load(checkpoint)
        info=cache[a]
        source=Source(model,info["preprocessor"],info["test"],info["y_test"],info["features"])
        source_prob=predict_probabilities(source,source.preprocessor.transform(source.x))
        target_prob=predict_probabilities(source,source.preprocessor.transform(cache[b]["test"]))
        target_label=cache[b]["y_test"]
        pchoice=target_prob.argmax(1)
        baseline=f1_score(source.y,source_prob.argmax(1),labels=model.classes_,average="macro",zero_division=0)
        groups=members[members.target.eq(b)].groupby("window_id")
        for window,idx in groups.test_index:
            ids=idx.to_numpy()
            actual=f1_score(target_label[ids],pchoice[ids],labels=model.classes_,average="macro",zero_division=0)
            rows.append(dict(source=a,target=b,window_id=window,multiclass_actual=actual,
                             multiclass_raw=soft_multiclass(target_prob[ids],pchoice[ids]),multiclass_baseline=baseline))
    result=pd.DataFrame(rows).merge(binary[["source","target","window_id","true_macro_f1","raw_macro_f1",
                                           "baseline_macro_f1"]],on=["source","target","window_id"],validate="one_to_one")
    assert len(result)==80
    result.to_csv(OUT/"shared_class_windows.csv",index=False)
    summary=[]
    for (a,b),group in result.groupby(["source","target"]):
        for metric,y,p in (("multiclass_raw","multiclass_actual","multiclass_raw"),
                           ("multiclass_baseline","multiclass_actual","multiclass_baseline"),
                           ("binary_raw","true_macro_f1","raw_macro_f1"),
                           ("binary_baseline","true_macro_f1","baseline_macro_f1")):
            summary.append(dict(source=a,target=b,metric=metric,**metrics_for_estimates(group[y],group[p])))
    pd.DataFrame(summary).to_csv(OUT/"shared_class_metrics.csv",index=False)

if __name__=="__main__":
    main()
