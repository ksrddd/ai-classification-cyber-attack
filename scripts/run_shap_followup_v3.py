"""Estimate sample-size sensitivity and predicted-class drift with archived models."""
from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.audit_crossdataset_v3 import rho
from scripts.run_netflow_followup_v3 import BASE, OUT, WORK
from scripts.run_explanation_drift import Source, predict_probabilities, rank_drift
from src.config.constants import RANDOM_STATE
from src.crossdataset.labels import SHARED_CLASSES

MODELS=("lightgbm","catboost")
NAMES=("ids2017","ids2018")
SEEDS=range(RANDOM_STATE,RANDOM_STATE+5)
CLASSES=LabelEncoder().fit(SHARED_CLASSES).classes_


def values(model, name: str, data: np.ndarray) -> np.ndarray:
    """Return exact native TreeSHAP in rows × features × class order."""
    if name=="catboost":
        from catboost import Pool
        result=model.get_feature_importance(Pool(data),type="ShapValues",thread_count=2)
        result=result[:,:,:-1]
    else:
        result=model.booster_.predict(data,pred_contrib=True,num_threads=2)
        result=result.reshape(len(data),len(CLASSES),data.shape[1]+1)[:,:,:-1]
    return result.transpose((0,2,1))


def profiles(model, name: str, x: np.ndarray, groups: np.ndarray, limit: int, rng: np.random.Generator) -> list:
    """Use a single batch for all class cohorts, preserving the nested sample order."""
    cohorts=[]
    for c in range(len(CLASSES)):
        ids=np.flatnonzero(groups==c)
        cohorts.append(rng.choice(ids,size=min(limit,len(ids)),replace=False))
    sizes=np.array([len(ids) for ids in cohorts])
    transformed=values(model,name,x[np.concatenate(cohorts)])
    return [np.abs(block[:,:,i]) for i,block in enumerate(np.split(transformed,np.cumsum(sizes)[:-1]))]


def score(name: str, seed: int) -> None:
    """Run two protocols for each archived model and seed."""
    rng=np.random.default_rng(seed)
    cv={dataset:joblib.load(BASE/f"_drift_seed_cache/{dataset}.joblib",mmap_mode="r") for dataset in NAMES}
    model_root=BASE/f"class_drift_all_models_v1/checkpoints/{name}_{seed}"
    sources={}
    refs={}
    for dataset,cache in cv.items():
        model=joblib.load(model_root/f"{dataset}.joblib")
        source=Source(model,cache["preprocessor"],cache["test"],cache["y_test"],cache["features"])
        sources[dataset]=source
        x=source.preprocessor.transform(source.x)
        refs[dataset]=profiles(model,name,x,source.y,128,rng)
    rows=[]
    for src,dst in permutations(NAMES,2):
        left,right=sources[src],sources[dst]
        transformed=left.preprocessor.transform(right.x)
        pred=predict_probabilities(left,transformed).argmax(1)
        pred_shapes=profiles(left.model,name,transformed,pred,32,rng)
        for mode,cap,right_profiles,right_features in (
            ("true_class_nested",32,refs[dst],right.preprocessor.feature_names),
            ("true_class_nested",128,refs[dst],right.preprocessor.feature_names),
            ("predicted_class",32,pred_shapes,left.preprocessor.feature_names),
        ):
            for c,label in enumerate(CLASSES):
                a,b=refs[src][c][:cap],right_profiles[c][:cap]
                actual=right.y==c
                link,overlap=None,None
                if len(a) and len(b):
                    columns=left.feature_names
                    av=pd.Series(a.mean(0),index=left.preprocessor.feature_names).reindex(columns,fill_value=0)
                    bv=pd.Series(b.mean(0),index=right_features).reindex(columns,fill_value=0)
                    link,overlap=rank_drift(av.to_numpy(),bv.to_numpy(),10,columns)
                rows.append(dict(model=name,seed=seed,source=src,target=dst,mode=mode,cap=cap,label=label,
                                 source_shap_rows=len(a),target_shap_rows=len(b),target_support=actual.sum(),
                                 target_predicted_support=(pred==c).sum(),shap_rank_similarity=link,
                                 top10_jaccard=overlap,transfer_recall=(pred[actual]==c).mean() if actual.any() else np.nan))
    pd.DataFrame(rows).to_csv(WORK/f"{name}_{seed}.shap.csv",index=False)


def collect() -> None:
    """Check class records and summarize model-specific inference descriptively."""
    frame=pd.concat([pd.read_csv(WORK/f"{name}_{seed}.shap.csv") for name in MODELS for seed in SEEDS])
    assert len(frame)==420
    frame.to_csv(OUT/"shap_class_followup.csv",index=False)
    summary=[]
    cols=["model","seed","source","target","mode","cap"]
    for keys,part in frame.groupby(cols):
        available=part.dropna(subset=["shap_rank_similarity","transfer_recall"])
        summary.append(dict(zip(cols,keys,strict=True))|dict(
            n_classes=len(available),min_target_rows=part.target_shap_rows.min(),
            median_target_rows=part.target_shap_rows.median(),n_at_cap=part.target_shap_rows.eq(keys[-1]).sum(),
            spearman_rank=rho(available.shap_rank_similarity,available.transfer_recall),
            spearman_jaccard=rho(available.top10_jaccard,available.transfer_recall)))
    pd.DataFrame(summary).to_csv(OUT/"shap_model_followup.csv",index=False)


def main() -> None:
    """Score or collect exact TreeSHAP follow-up runs."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    args=parser.parse_args()
    if args.model:
        score(args.model,args.seed)
    else:
        collect()

if __name__=="__main__":
    main()
