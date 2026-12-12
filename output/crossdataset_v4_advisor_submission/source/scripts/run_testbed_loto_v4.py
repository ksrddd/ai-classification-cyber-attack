"""Build testbed folds and score offline IDS windows without target-label inputs."""
from __future__ import annotations

import argparse
from itertools import permutations
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from shap import TreeExplainer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_testbed_loto_v4 import CFG, CIC, NF, DATASETS, OUT, WORK, sha
from scripts.run_explanation_drift import Source, domain_auc, mmd_squared, predict_probabilities, rank_drift, sample_positions, shap_array
from scripts.run_f1_estimator_comparison import EPSILON, logit_feature
from src.config.constants import RANDOM_STATE
from src.crossdataset.labels import SHARED_CLASSES
from src.ids2018.models import build_model
from src.ids2018.preprocessing import Ids2018Preprocessor

PAIRS=[*permutations(CIC,2),*permutations(NF,2)]
KEY=["source","target","panel","window_id"]
BASE_METRICS=("attack_recall","fpr","balanced_accuracy")
BASELINE="source_validation"
FOLD_MEDIAN="fold_median"
BED={name:group for group,members in CFG["testbeds"].items() for name in members}


def guard() -> None:
    """Fail closed if the audited config has changed."""
    path=OUT/"config.json"
    assert (OUT/"audit_report.md").is_file()
    assert sha(path)==(OUT/"config.sha256").read_text().split()[0]
    assert path.read_bytes()==(ROOT/"configs/crossdataset_testbed_loto_v4.json").read_bytes()


def plan_splits() -> None:
    """Write every fold's source, target, role and window basis before fitting."""
    geometry=pd.read_csv(OUT/"window_geometry.csv")
    sizes=geometry.groupby(["dataset","panel"]).size().to_dict()
    rows=[]
    folds=[]
    for held in CFG["testbeds"]:
        fit_datasets=[d for d in DATASETS if BED[d]!=held]
        for panel in CFG["families"]:
            if panel=="row_order_sensitivity" and held!="CIC17":
                continue
            fit_panel="chronological" if panel=="row_order_sensitivity" else panel
            train_pairs=[]
            test_pairs=[]
            for a,b in PAIRS:
                if BED[b]==held:
                    role="test" if sizes.get((b,panel),0) else "test_unavailable"
                    n=sizes.get((b,panel),0)
                    if n:
                        test_pairs.append(f"{a}->{b}")
                    observed=panel
                elif BED[a]==held:
                    role,n="excluded",0
                    observed=fit_panel
                else:
                    observed=fit_panel
                    n=sizes.get((b,observed),0)
                    role="train" if n else "train_unavailable"
                    if n:
                        train_pairs.append(f"{a}->{b}")
                rows.append(dict(heldout_testbed=held,panel=panel,source=a,target=b,source_testbed=BED[a],
                                 target_testbed=BED[b],role=role,observed_panel=observed,n_windows=n))
            folds.append(dict(heldout_testbed=held,panel=panel,training_datasets=fit_datasets,
                              heldout_datasets=CFG["testbeds"][held],training_directions=train_pairs,
                              test_directions=test_pairs))
    frame=pd.DataFrame(rows)
    fit=frame.query("role=='train'")
    assert (fit.source_testbed!=fit.heldout_testbed).all() and (fit.target_testbed!=fit.heldout_testbed).all()
    assert frame.query("role=='test'").target_testbed.eq(frame.query("role=='test'").heldout_testbed).all()
    frame.to_csv(OUT/"split_manifest.csv",index=False)
    (OUT/"split_manifest.json").write_text(json.dumps(folds,indent=2)+"\n")


def fit_source(name: str) -> None:
    """Refit the existing v3 LightGBM recipe on the corrected, audited columns."""
    x,y,ref,ref_y,_,_,_=joblib.load(WORK/f"{name}.cohort.joblib",mmap_mode="r")
    if name in CIC[:2]:
        encoder=LabelEncoder().fit(SHARED_CLASSES)
        assert encoder.classes_[0]=="Benign"
        y=encoder.transform(y)
        ref_y=encoder.transform(ref_y)
    else:
        y=y.to_numpy()
        ref_y=ref_y.to_numpy()
    prep=Ids2018Preprocessor()
    model=build_model(CFG["classifier"]).set_params(n_jobs=CFG["threads_per_worker"],verbosity=-1)
    assert model.random_state==RANDOM_STATE
    model.fit(prep.fit_transform(x),y)
    names=list(x)
    source=Source(model,prep,ref,ref_y,names)
    joblib.dump(source,WORK/f"{name}.model.joblib")
    pd.DataFrame({"dataset":name,"candidate_feature":names,
                  "fitted_feature":[f in prep.feature_names for f in names]}).to_csv(WORK/f"{name}.fitted.csv",index=False)


def rates(tp: float,fp: float,fn: float,tn: float) -> dict[str,float]:
    """Return rates with undefined values when their class denominator is zero."""
    recall=tp/(tp+fn) if tp+fn else np.nan
    fpr=fp/(fp+tn) if fp+tn else np.nan
    return dict(attack_recall=recall,fpr=fpr,balanced_accuracy=(1+recall-fpr)/2)


def expected(prob: np.ndarray, positive: np.ndarray) -> dict[str,float]:
    """Use fixed hard predictions and soft class counts."""
    return rates(prob[positive].sum(),(1-prob[positive]).sum(),
                 prob[~positive].sum(),(1-prob[~positive]).sum())


def blind(source: Source, target_x: pd.DataFrame, windows: dict) -> tuple[pd.DataFrame,np.ndarray]:
    """Predict from features and members only. Target truth is absent from this API."""
    assert list(target_x)==source.feature_names
    x_ref=source.preprocessor.transform(source.x)
    x_t=source.preprocessor.transform(target_x)
    p_ref=1-predict_probabilities(source,x_ref)[:,0]
    p=1-predict_probabilities(source,x_t)[:,0]
    gate=CFG["hard_attack_threshold"]
    source_positive=p_ref>=gate
    positive=p>=gate
    y_ref=source.y!=0
    baseline=expected(y_ref,source_positive)
    tpr,fpr=baseline["attack_recall"],baseline["fpr"]
    calibration=LogisticRegression(random_state=RANDOM_STATE).fit(logit_feature(p_ref),y_ref)
    calibrated=calibration.predict_proba(logit_feature(p))[:,1]
    threshold=np.quantile(np.maximum(p_ref,1-p_ref),1-(source_positive==y_ref).mean())
    explainer=TreeExplainer(source.model,feature_perturbation="tree_path_dependent")

    def explain(matrix: np.ndarray) -> np.ndarray:
        values=explainer.shap_values(matrix,check_additivity=False)
        return np.abs(shap_array(values,*matrix.shape)[:,:,0])

    limit=CFG["shap_rows"]
    profile=explain(x_ref[sample_positions(len(x_ref),limit)]).mean(0)
    ref=x_ref[sample_positions(len(x_ref),CFG["distribution_rows"])]
    choices={key:ids[sample_positions(len(ids),limit)] for key,ids in windows.items()}
    unique=np.unique(np.concatenate(list(choices.values())))
    value=explain(x_t[unique])
    rows=[]
    for (panel,key),ids in windows.items():
        local_predict=positive[ids]
        prev=np.clip((local_predict.mean()-fpr)/(tpr-fpr),0,1) if abs(tpr-fpr)>EPSILON else np.nan
        bbse=rates(prev*tpr,(1-prev)*fpr,prev*(1-tpr),(1-prev)*(1-fpr))
        estimates={"raw":expected(p[ids],local_predict),"sigmoid":expected(calibrated[ids],local_predict),
                   "bbse":bbse,BASELINE:baseline}
        ref_target=x_t[ids[sample_positions(len(ids),CFG["distribution_rows"])]]
        rho,jaccard=rank_drift(profile,value[np.searchsorted(unique,choices[(panel,key)])].mean(0),
                              CFG["shap_top_k"],source.preprocessor.feature_names)
        conf=np.maximum(p[ids],1-p[ids])
        rows.append(dict(panel=panel,window_id=key,n_flows=len(ids),pred_attack_rate=local_predict.mean(),
                         bbse_prevalence=prev,domain_auc=domain_auc(ref,ref_target),mmd2=mmd_squared(ref,ref_target),
                         mean_conf=conf.mean(),atc=(conf>=threshold).mean(),
                         shap_rank_dist=np.nan if rho is None else 1-rho,
                         shap_top10_dist=np.nan if jaccard is None else 1-jaccard,
                         **{f"{method}_{metric}":v for method,out in estimates.items() for metric,v in out.items()}))
    return pd.DataFrame(rows),positive


def score(source_name: str,target_name: str) -> None:
    """Commit blind features and predictions to disk before attaching target outcomes."""
    assert (source_name,target_name) in PAIRS
    source=joblib.load(WORK/f"{source_name}.model.joblib",mmap_mode="r")
    archive=joblib.load(WORK/f"{target_name}.cohort.joblib",mmap_mode="r")
    target,windows=archive[4],archive[6]
    blind_rows,positive=blind(source,target,windows)
    prefix=WORK/f"{source_name}__{target_name}"
    blind_rows.assign(source=source_name,target=target_name).to_csv(prefix.with_suffix(".blind.csv"),index=False)
    records=[]
    for (panel,key),ids in windows.items():
        truth=archive[5][ids]
        hard=positive[ids]
        tp,fp,fn,tn=[int(bit.sum()) for bit in (truth&hard,~truth&hard,truth&~hard,~truth&~hard)]
        result=rates(tp,fp,fn,tn)
        records.append(dict(panel=panel,window_id=key,tp=tp,fp=fp,fn=fn,tn=tn,
                            **{f"true_{metric}":v for metric,v in result.items()}))
    pd.DataFrame(records).assign(source=source_name,target=target_name).to_csv(prefix.with_suffix(".truth.csv"),index=False)


def collect() -> None:
    """Assemble read-only blind and truth artifacts for subsequent meta-estimation."""
    for tag in ("blind","truth"):
        all_rows=pd.concat([pd.read_csv(WORK/f"{a}__{b}.{tag}.csv") for a,b in PAIRS],ignore_index=True)
        assert not all_rows.duplicated(KEY).any()
        all_rows.to_csv(OUT/f"window_{tag}.csv",index=False)
    pd.concat([pd.read_csv(WORK/f"{a}.fitted.csv") for a in DATASETS],ignore_index=True).to_csv(
        OUT/"fitted_features.csv",index=False)


def main() -> None:
    """Execute the requested stage only after the audit is available."""
    parser=argparse.ArgumentParser(description=__doc__)
    stages=parser.add_mutually_exclusive_group(required=True)
    stages.add_argument("--split",action="store_true")
    stages.add_argument("--fit",choices=DATASETS)
    stages.add_argument("--direction",choices=DATASETS,nargs=2)
    stages.add_argument("--collect",action="store_true")
    args=parser.parse_args()
    guard()
    if args.split:
        plan_splits()
    else:
        assert (OUT/"split_manifest.csv").is_file()
        if args.fit:
            fit_source(args.fit)
        elif args.direction:
            score(*args.direction)
        else:
            collect()


if __name__=="__main__":
    main()
