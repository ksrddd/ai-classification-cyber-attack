"""Audit archived window predictions and per-class attributions for v3."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_crossdataset_class_stats_v2 import BASE, STRATUM, infer
from scripts.run_explanation_drift import rank_drift
from scripts.run_f1_dataset_holdout import evaluate_folds
from src.config.constants import RANDOM_STATE

OUT = BASE / "archive_audit_v3"
WINDOW = BASE / "f1_window_analysis_v2"
CLASS = BASE / "class_drift_all_models_v1"
KEY = ["source", "target", "window_id"]


def archived_windows() -> None:
    """Compare Ridge fit populations and report directional AUC and rank scores."""
    raw = pd.read_csv(BASE / "f1_dataset_holdout_v1/windows.csv", float_precision="round_trip")
    raw["window_id"] = raw.capture + "#" + raw.window.astype(str)
    old_mixed = raw.query("n_attack > 0 and n_benign > 0")
    v2 = pd.read_csv(WINDOW / "window_predictions.csv", float_precision="round_trip")
    preds = pd.read_csv(WINDOW / "dataset_holdout_predictions.csv", float_precision="round_trip")
    for family in ("legacy", "mixed"):
        group = preds.query("metric == 'macro_f1' and family == @family").copy()
        group["error"] = (group.truth - group.prediction).abs()
        const = group.query("estimator == 'const05'").set_index(KEY).error
        group["const_error"] = group.set_index(KEY).index.map(const)
        group.loc[group.error.isna(), "const_error"] = np.nan
        result = group.groupby(["source", "target", "estimator"]).agg(
            n=("error", "count"), mae=("error", "mean"), mae_05=("const_error", "mean"),
        ).reset_index()
        result["beats_05"] = result.mae.lt(result.mae_05 - 1e-12)
        result.to_csv(OUT / f"cic_{family}_vs_05.csv", index=False)
    refit, _ = evaluate_folds(old_mixed)
    checks = [
        ("v1_fit_all_then_subset", old_mixed.ridge, old_mixed.macro_f1),
        ("v1_inputs_refit_on_mixed", refit.ridge, refit.macro_f1),
    ]
    for family, method in (("legacy", "ridge_core"), ("legacy", "ridge_broad"), ("mixed", "ridge_broad")):
        selected = preds.query("metric == 'macro_f1' and family == @family and estimator == @method")
        checks.append((f"v2_{family}_{method}", selected.prediction, selected.truth))
    pd.DataFrame([{"case": name, "n": len(y), "mae": (p-y).abs().mean()}
                  for name,p,y in checks]).to_csv(OUT / "ridge_precision_audit.csv", index=False)
    records=[]
    for (family, src, dst), rows in v2.groupby(["family","source","target"]):
        for scope, part in (("all", rows), ("both_classes", rows.query("n_attack>0 and n_benign>0"))):
            auc=part.domain_auc
            records.append(dict(family=family,source=src,target=dst,scope=scope,n=len(part),
                                auc_min=auc.min(),auc_median=auc.median(),auc_max=auc.max(),
                                conf_rho=rho(part.mean_conf,part.true_macro_f1),
                                atc_rho=rho(part.atc,part.true_macro_f1)))
    pd.DataFrame(records).to_csv(OUT / "cic_direction_signals.csv",index=False)


def rho(a: pd.Series, b: pd.Series) -> float:
    """Return rank correlation only when both variables have multiple values."""
    return float(spearmanr(a,b).statistic) if a.nunique()>1 and b.nunique()>1 else np.nan


def archived_classes() -> None:
    """Recover additional rank similarities and verify the stored LR seeds."""
    rows = pd.read_csv(CLASS / "class_drift.csv")
    profile = pd.read_csv(CLASS / "attributions.csv").pivot(
        index=["model","seed","class","dataset"],columns="feature",values="mean_abs_shap",
    )
    measures=[]
    for model, seed, label, source, target in rows[["model","seed","class","source","target"]].itertuples(index=False,name=None):
        left=profile.loc[(model,seed,label,source)]
        right=profile.loc[(model,seed,label,target)]
        measures.append({**{f"jaccard_{k}":rank_drift(left.values,right.values,k,left.index.to_list())[1]
                            for k in (5,10,20)},
                         "feature_tau_b":kendalltau(left,right).statistic})
    rows=rows.join(pd.DataFrame(measures))
    np.testing.assert_allclose(rows.jaccard_10,rows.shap_top_10_jaccard,atol=1e-14)
    rows["both_zero"]=rows.groupby(["model","seed","class"]).transfer_recall.transform(lambda x:x.eq(0).all())
    rows["class_code"]=pd.Categorical(rows["class"]).codes
    rng=np.random.default_rng(RANDOM_STATE)
    k=rows["class"].nunique()
    priorities=np.stack([rng.permutation(k) for _ in range(10_000)])
    draws=rng.multinomial(k,np.full(k,1/k),size=10_000)
    output=[]
    for scope,frame in (("full",rows),("exclude_zero_both",rows[~rows.both_zero])):
        for signal in ("jaccard_5","jaccard_10","jaccard_20","shap_spearman"):
            output.append(dict(scope=scope,signal=signal,model="pooled",source="all",target="all",
                               **infer(frame,signal,priorities,draws)))
            for (model,source,target), part in frame.groupby(["model","source","target"]):
                output.append(dict(scope=scope,signal=signal,model=model,source=source,target=target,
                                   **infer(part,signal,priorities,draws)))
    pd.DataFrame(output).to_csv(OUT/"class_inference.csv",index=False)
    rows[rows.both_zero].groupby(["model","seed","class"]).size().rename("removed_directions").to_csv(
        OUT/"filtered_classes.csv")
    kendall=[]
    for keys,part in rows.groupby(STRATUM):
        kendall.append(dict(zip(STRATUM,keys,strict=True)) |
                       {"tau_b":kendalltau(part.feature_tau_b,part.transfer_recall).statistic})
    pd.DataFrame(kendall).to_csv(OUT/"kendall_by_seed.csv",index=False)
    lr=[]
    for dataset in ("ids2017","ids2018"):
        reference=None
        for seed in range(RANDOM_STATE,RANDOM_STATE+5):
            model=joblib.load(CLASS/f"checkpoints/logistic_regression_{seed}/{dataset}.joblib")
            params=np.r_[model.coef_.ravel(),model.intercept_]
            if reference is None:
                reference=params
            lr.append(dict(dataset=dataset,seed=seed,random_state=model.random_state,solver=model.solver,
                           max_abs_parameter_delta=np.max(np.abs(params-reference))))
    pd.DataFrame(lr).to_csv(OUT/"lr_checkpoint_audit.csv",index=False)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    archived_windows()
    archived_classes()
