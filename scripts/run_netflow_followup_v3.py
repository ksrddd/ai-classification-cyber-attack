"""Extend NF-BoT's evaluation pool without touching the archived IDS training split."""
from __future__ import annotations

import argparse
import hashlib
from itertools import permutations
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_netflow_v3 import BASE, DATASETS, INVENTORY, ORDER, ROOT
from scripts.run_crossdataset_windows_v2 import WindowScorer, mixed_windows, expected, metrics
from scripts.run_explanation_drift import TRAINING_SAMPLE, predict_probabilities
from scripts.run_f1_estimator_comparison import THRESHOLD, fit_reference, logit_feature, label_shift_estimate
from src.crossdataset.splits import chronological_split
from src.config.constants import RANDOM_STATE

OUT=BASE/"followup_v3"
STAGE=ROOT/"tmp/netflow-v3"
WORK=ROOT/"tmp/crossdataset-v3-followup"
BOT=DATASETS[0]


def staged(name: str):
    """Load the local source model, preprocessing and v3 test row order."""
    return joblib.load(STAGE/f"{name}.joblib",mmap_mode="r")[0]


def read_metadata(name: str) -> None:
    """Reconstruct the v3 test membership and retain metadata outside the model."""
    info=pd.read_csv(INVENTORY).set_index("dataset").loc[name]
    source=staged(name)
    file=ROOT/info.local_path
    with file.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha1").hexdigest()==info.sha1
    rng=np.random.default_rng(RANDOM_STATE)
    sampled=np.sort(rng.choice(int(info.flow_rows),TRAINING_SAMPLE,replace=False))
    fields=[ORDER,"Label","IPV4_DST_ADDR"]
    bot=name==BOT
    if bot:
        fields+=source.feature_names
    picked=[]
    benign=[]
    offset=0
    for chunk in pd.read_csv(file,usecols=fields,chunksize=100_000):
        end=offset+len(chunk)
        lo,hi=sampled.searchsorted([offset,end])
        if hi>lo:
            picked.append(chunk.iloc[sampled[lo:hi]-offset][[ORDER,"Label","IPV4_DST_ADDR"]])
        if bot:
            benign.append(chunk[chunk.Label.eq(0)])
        offset=end
    assert offset==int(info.flow_rows)
    meta=pd.concat(picked).assign(csv_row=sampled).reset_index(drop=True)
    part=chronological_split(meta.Label,meta[ORDER],seed=RANDOM_STATE)
    test=meta.iloc[part.test].sort_values(ORDER,kind="stable").reset_index(drop=True)
    np.testing.assert_array_equal(test.Label,source.y)
    if bot:
        extend_bot(source,test,meta.iloc[part.train],sampled,pd.concat(benign))
    test["day"]=pd.to_datetime(test[ORDER],unit="ms",utc=True).dt.strftime("%Y-%m-%d")
    subnet=test.IPV4_DST_ADDR.str.extract(r"^(\d+\.\d+\.\d+)\.\d+$",expand=False)
    locations=sorted(subnet.dropna().unique())
    test["subnet"]=subnet.map({net:f"{name}-group-{j:03}" for j,net in enumerate(locations,1)})
    joblib.dump(test[["csv_row","day","subnet"]],WORK/f"{name}.metadata.joblib")


def extend_bot(source, test: pd.DataFrame, train: pd.DataFrame, sampled: np.ndarray, benign: pd.DataFrame) -> None:
    """Sample disjoint windows from v3 test attacks and conservatively held-out benign."""
    all_benign=benign.sort_values(ORDER,kind="stable")
    train_max=int(train.loc[train.Label.eq(0),ORDER].max())
    cutoff_index=int(round(.7*len(all_benign)))
    raw_tail=all_benign.iloc[cutoff_index:]
    extra=raw_tail[raw_tail[ORDER].gt(train_max)&~raw_tail.index.isin(sampled)]
    assert len(extra)+test.Label.eq(0).sum()>=1900
    assert not extra.index.isin(train.csv_row).any() and extra[ORDER].gt(train_max).all()
    existing=test.copy()
    existing["origin"]="v3_test"
    augmentation=extra[[ORDER,"Label"]].assign(csv_row=extra.index,origin="additional_temporal_holdout")
    full_meta=pd.concat([existing[[ORDER,"Label","csv_row","origin"]],augmentation],ignore_index=True)
    features=pd.concat([source.x,extra[source.feature_names]],ignore_index=True)
    np.testing.assert_array_equal(full_meta.Label.iloc[:len(test)],source.y)
    windows=mixed_windows(full_meta.Label.to_numpy(dtype=bool))
    records=[]
    for key,ids in windows.items():
        recorded=full_meta.iloc[ids].copy()
        assert recorded.csv_row.nunique()==2000
        records.append(recorded.assign(window_id=key))
    pd.concat(records,ignore_index=True).to_csv(OUT/"bot_mixed_membership.csv",index=False)
    pd.DataFrame([dict(full_benign=len(all_benign),raw_tail_benign=len(raw_tail),v3_test_benign=test.Label.eq(0).sum(),
                            extra_benign=len(extra),v3_test_attack=test.Label.eq(1).sum(),
                            original_benign_train_max_ms=train_max,raw_tail_cutoff_ms=int(raw_tail[ORDER].iloc[0]),
                            added_benign_min_ms=int(extra[ORDER].min()))]).to_csv(OUT/"bot_pool_audit.csv",index=False)
    joblib.dump((features,full_meta.Label.to_numpy(dtype=bool),windows),WORK/"bot_extended.joblib")


def score_bot(name: str) -> None:
    """Apply unchanged source model and v3 window scoring to the new target windows."""
    x,y,windows=joblib.load(WORK/"bot_extended.joblib",mmap_mode="r")
    score=WindowScorer(staged(name)).score(x,y,windows).assign(source=name,target=BOT,family="mixed")
    score.to_csv(WORK/f"{name}.bot.csv",index=False)


def group_performance() -> None:
    """Compute daily and subnet outcomes on original held-out NetFlow rows."""
    sources={name:staged(name) for name in DATASETS}
    metadata={name:joblib.load(WORK/f"{name}.metadata.joblib") for name in DATASETS}
    rows=[]
    for a,b in permutations(DATASETS,2):
        source,target=sources[a],sources[b]
        reference=fit_reference(source,0)
        ref_prob=1-predict_probabilities(source,source.preprocessor.transform(source.x))[:,0]
        atc=np.quantile(np.maximum(ref_prob,1-ref_prob),1-np.mean((ref_prob>=THRESHOLD)==source.y))
        p=1-predict_probabilities(source,source.preprocessor.transform(target.x))[:,0]
        q=reference.classifier.predict_proba(logit_feature(p))[:,1]
        pred=p>=THRESHOLD
        meta=metadata[b]
        for kind in ("day","subnet"):
            for group,ids in meta.groupby(kind).indices.items():
                if kind=="subnet" and len(ids)<2000:
                    continue
                y=target.y[ids].astype(bool)
                pred_local=pred[ids]
                conf=np.maximum(p[ids],1-p[ids])
                pi,bb=label_shift_estimate(pred_local.mean(),reference.tpr,reference.fpr)
                scores={"true":expected(y,pred_local),"raw":expected(p[ids],pred_local),
                        "sigmoid":expected(q[ids],pred_local)}
                if pi is not None:
                    t,f=reference.tpr,reference.fpr
                    scores["bbse"]=metrics(pi*t,(1-pi)*f,pi*(1-t),(1-pi)*(1-f))
                rows.append(dict(source=a,target=b,kind=kind,group=group,n=len(ids),n_attack=y.sum(),
                                 conf=conf.mean(),atc=(conf>=atc).mean(),source_baseline=reference.macro_f1,
                                 **{f"{prefix}_{key}":val for prefix,record in scores.items() for key,val in record.items()}))
    pd.DataFrame(rows).to_csv(OUT/"netflow_groups.csv",index=False)
    cic=pd.read_csv(BASE/"window_audit_v2/windows.csv")
    capture=cic.window_id.str.rsplit("#",n=1).str[0]
    cic["day"]=capture.where(cic.target.ne("ids2017"),capture.str.split("-",n=1).str[0])
    cic["tp"]=(cic.n_attack*cic.attack_recall.fillna(0)).round().astype(int)
    cic["fp"]=(cic.n_benign*cic.fpr.fillna(0)).round().astype(int)
    groups=[]
    for (a,b,day),part in cic.groupby(["source","target","day"]):
        n_a,n_b,tp,fp=part[["n_attack","n_benign","tp","fp"]].sum()
        groups.append(dict(source=a,target=b,day=day,n=n_a+n_b,n_attack=n_a,
                           **metrics(tp,fp,n_a-tp,n_b-fp)))
    pd.DataFrame(groups).to_csv(OUT/"cic_grouped_days.csv",index=False)


def main() -> None:
    """Execute a distinct metadata, scoring or grouping phase."""
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--metadata",choices=DATASETS)
    modes.add_argument("--score-bot",choices=DATASETS[1:])
    modes.add_argument("--groups",action="store_true")
    opt=parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    if opt.metadata:
        read_metadata(opt.metadata)
    elif opt.score_bot:
        score_bot(opt.score_bot)
    else:
        group_performance()


if __name__=="__main__":
    main()
