"""Use fixed CIC source classifiers to group target explanations by predicted class."""
from pathlib import Path
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from shap import TreeExplainer
from sklearn.preprocessing import LabelEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.audit_crossdataset_v3 import BASE, rho
from scripts.run_explanation_drift import TOP_K, rank_drift, shap_array, Source, predict_probabilities
from src.config.constants import RANDOM_STATE
from src.crossdataset.labels import SHARED_CLASSES

OUT=BASE/"class_drift_pilot_v3"
PER_CLASS=32


def main() -> None:
    """Explain by predicted target class, then evaluate against target recall."""
    OUT.mkdir(exist_ok=True)
    classes=LabelEncoder().fit(SHARED_CLASSES).classes_
    checkpoint=BASE/f"class_drift_all_models_v1/checkpoints/lightgbm_{RANDOM_STATE}"
    prepare={name:joblib.load(BASE/f"_drift_seed_cache/{name}.joblib",mmap_mode="r")
             for name in ("ids2017","ids2018")}
    rows=[]
    profiles=[]
    for src,dst in (("ids2017","ids2018"),("ids2018","ids2017")):
        cache=prepare[src]
        model=joblib.load(checkpoint/f"{src}.joblib")
        source=Source(model,cache["preprocessor"],cache["test"],cache["y_test"],cache["features"])
        x=source.preprocessor.transform(cache["test"])
        y=source.preprocessor.transform(prepare[dst]["test"])
        predicted=predict_probabilities(source,y).argmax(axis=1)
        rng=np.random.default_rng(RANDOM_STATE)
        explain=TreeExplainer(model,feature_perturbation="tree_path_dependent")
        def profile(data: np.ndarray, ids: np.ndarray, label: int) -> np.ndarray:
            sample=data[rng.choice(ids,min(len(ids),PER_CLASS),replace=False)]
            return np.abs(shap_array(explain.shap_values(sample,check_additivity=False),*sample.shape)[:,:,label]).mean(0)
        for code,label in enumerate(classes):
            source_rows=np.flatnonzero(cache["y_test"]==code)
            target_rows=np.flatnonzero(predicted==code)
            top=np.nan
            rank=np.nan
            if len(source_rows) and len(target_rows):
                source_profile=profile(x,source_rows,code)
                target_profile=profile(y,target_rows,code)
                names=source.preprocessor.feature_names
                rank,top=rank_drift(source_profile,target_profile,TOP_K,names)
                profiles.extend(dict(source=src,target=dst,label=label,feature=name,source_shap=a,target_shap=b)
                                for name,a,b in zip(names,source_profile,target_profile,strict=True))
            actual=prepare[dst]["y_test"]==code
            rows.append(dict(source=src,target=dst,label=label,n_source_shap=min(PER_CLASS,len(source_rows)),
                             n_target_shap=min(PER_CLASS,len(target_rows)),target_predicted_support=len(target_rows),
                             rank_similarity=rank,top10_jaccard=top,target_support=actual.sum(),
                             transfer_recall=np.mean(predicted[actual]==code) if actual.any() else np.nan))
    results=pd.DataFrame(rows)
    results.to_csv(OUT/"predicted_class_shap.csv",index=False)
    pd.DataFrame(profiles).to_csv(OUT/"profiles.csv",index=False)
    summary=[]
    fig,axes=plt.subplots(1,2,figsize=(8,3.5),layout="constrained")
    for axis,((src,dst),group) in zip(axes,results.groupby(["source","target"]),strict=True):
        part=group.dropna(subset=["rank_similarity","transfer_recall"])
        summary.append(dict(source=src,target=dst,n_classes=len(part),rho=rho(part.rank_similarity,part.transfer_recall),
                            tau_b=kendalltau(part.rank_similarity,part.transfer_recall).statistic))
        axis.scatter(part.rank_similarity,part.transfer_recall,color="#186875")
        axis.set(title=f"{src} → {dst}",xlabel="SHAP rank similarity",ylabel="Transfer recall",ylim=(-.04,1.04))
    pd.DataFrame(summary).to_csv(OUT/"pilot_correlations.csv",index=False)
    fig.savefig(OUT/"predicted_class_shap.png",dpi=165)

if __name__=="__main__":
    main()
