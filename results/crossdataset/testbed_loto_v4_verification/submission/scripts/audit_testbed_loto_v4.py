"""Audit local corpus schemas, raw labels, train/test chronology and window membership."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import joblib
import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_explanation_drift import metadata_for_capture_dates, read_selected
from scripts.run_netflow_v3 import DATASETS as NF, INVENTORY, ORDER
from scripts.run_unsw_holdout import capture_metadata, feature_mapping, read_csv_positions, UNSW_LABELS
from src.config.constants import RANDOM_STATE
from src.crossdataset import loaders
from src.crossdataset.labels import IDS2017_TO_SHARED, IDS2018_TO_SHARED
from src.crossdataset.sampling import sample
from src.crossdataset.schema import IDS2017_TO_CANONICAL, IDS2018_TO_CANONICAL
from src.crossdataset.splits import chronological_split
from src.data.label_mapping import RAW_TO_MULTICLASS

OUT=ROOT/"results/crossdataset/testbed_loto_v4"
WORK=ROOT/"tmp/testbed_loto_v4"
CFG=json.loads((OUT/"config.json").read_text())
CIC=("ids2017","ids2018","cic_unsw_nb15")
DATASETS=CIC+NF
UNSW=ROOT.parents[1]/"CICFlowMeter_out.csv"
BASE=OUT.parent


def sha(path: Path, algo: str="sha256") -> str:
    """Hash input bytes for provenance."""
    with path.open("rb") as f:
        return hashlib.file_digest(f,algo).hexdigest()


def family(label: str) -> str:
    """Keep DoS and DDoS separate in the audit vocabulary."""
    key=re.sub(r"[^a-z0-9]+","",label.casefold())
    if key.startswith("ddos"):
        return "DDoS"
    if key.startswith("dos"):
        return "DoS"
    if key in {"benign","normal"}:
        return "Benign"
    if key in {"infilteration","infiltration"}:
        return "Infiltration"
    return label.strip()


def cic_unit(name: str) -> str:
    """Describe CICFlowMeter units from its feature dictionary and implementation."""
    if "Duration" in name or "IAT" in name or name.startswith(("Active ","Idle ")):
        return "microsecond"
    if name.endswith("Packets/s"):
        return "packets/s"
    if name=="Flow Bytes/s" or "Bulk Rate" in name:
        return "bytes/s"
    if name=="Packet Length Variance":
        return "bytes^2"
    if name=="Down/Up Ratio":
        return "ratio"
    if name=="Destination Port":
        return "port number"
    if ("Packet" in name and ("Len" not in name and "Size" not in name)) or "Flags" in name or "Flag Count" in name or name=="act_data_pkt_fwd":
        return "count or mean count"
    return "bytes"


def nf_unit(name: str, desc: str) -> str:
    """Recover documented NetFlow units without guessing undocumented IAT scaling."""
    low=desc.casefold()
    if "_IAT_" in name:
        return "not specified in supplied feature dictionary"
    if "milliseconds" in low or "msec" in low:
        return "millisecond"
    if "bytes/sec" in low:
        return "bytes/s"
    if "(bps)" in low:
        return "bits/s"
    if "byte" in low or "LEN" in name or name.endswith(("FLOW_PKT","WIN_MAX_IN","WIN_MAX_OUT")):
        return "bytes"
    if "packets" in low:
        return "count"
    return "native code/count (no conversion)"


def cic_data(name: str) -> tuple[pd.DataFrame,pd.DataFrame,dict,list,Path]:
    """Project clean metadata first, then read predictors only at audited sample positions."""
    if name=="cic_unsw_nb15":
        mapping=feature_mapping(UNSW)
        path=UNSW
        data=pd.read_csv(path,usecols=["Timestamp","Label"])
        labels=data.Label.astype(str)
        raw_counts=labels.value_counts().to_dict()
        key=labels.str.strip().str.casefold()
        assert set(key)<=UNSW_LABELS
        meta=capture_metadata(data.Timestamp)
        meta=meta.assign(order=meta.order.astype("datetime64[ns]").astype("int64"),
                         train_label=key.ne("benign").astype(int),row_id=meta.index)
        reserved=pd.read_csv(BASE/"unsw_holdout_v1/sampled_positions.csv").csv_row
        eligible=meta.index.difference(reserved).to_numpy()
        chosen=np.sort(np.random.default_rng(RANDOM_STATE).choice(eligible,CFG["rows_per_dataset"],replace=False))
        cohort=meta.loc[chosen].reset_index(drop=True)
        original=[col for col,dst in mapping.items() if dst not in CFG["cic_exclude"]]
        features=read_csv_positions(path,chosen,original).rename(columns=mapping)
    else:
        is17=name=="ids2017"
        path=loaders.IDS2017_PARQUET if is17 else loaders.IDS2018_PARQUET
        mapping=IDS2017_TO_CANONICAL if is17 else IDS2018_TO_CANONICAL
        file=ParquetFile(path)
        cols=["Label","_row_index","source_file"] if is17 else ["Label","Timestamp"]
        m=file.read(columns=cols).to_pandas()
        raw_counts=m.Label.astype(str).value_counts().to_dict()
        if is17:
            meta=pd.DataFrame({"order":m["_row_index"],"capture":m.source_file})
        else:
            filenames=list(json.loads(path.with_suffix(".meta.json").read_text())["rows_kept_per_file"])
            meta=metadata_for_capture_dates(m.Timestamp,filenames)
            meta["order"]=meta.order.astype("datetime64[ns]").astype("int64")
        mapped=m.Label.astype(str).map(IDS2017_TO_SHARED if is17 else IDS2018_TO_SHARED)
        meta=meta.assign(train_label=mapped,row_id=meta.index).dropna(subset=["train_label"])
        cohort=sample(meta,"train_label",target=CFG["rows_per_dataset"],seed=RANDOM_STATE)
        original=[col for col,dst in mapping.items() if dst not in CFG["cic_exclude"]]
        features=read_selected(file,cohort.row_id.to_numpy(),original).rename(columns=mapping)
    names=list(dict.fromkeys(mapping.values()))
    features=features[[x for x in names if x not in CFG["cic_exclude"]]]
    info=[dict(dataset=name,source_column=col,canonical_column=dst,unit=cic_unit(dst),
               used=dst in features.columns,conversion="identity",note="CICFlowMeter") for col,dst in mapping.items()]
    return features,cohort,raw_counts,info,path


def net_data(name: str) -> tuple[pd.DataFrame,pd.DataFrame,dict,list,Path,pd.DataFrame]:
    """Audit original label pairs across the full CSV and reproduce the seeded cohort."""
    entry=pd.read_csv(INVENTORY).set_index("dataset").loc[name]
    path=ROOT/entry.local_path
    assert sha(path,"sha1")==entry.sha1
    dictionary=pd.read_csv(path.parent/"NetFlow_v3_Features.csv",encoding="cp1252")
    descriptions=dict(zip(dictionary.iloc[:,0].str.strip(),dictionary.iloc[:,1],strict=True))
    headers=list(pd.read_csv(path,nrows=0).columns)
    use=[c for c in headers if c not in CFG["netflow_exclude"]]
    info=[dict(dataset=name,source_column=c,canonical_column=c,unit=nf_unit(c,descriptions.get(c,"")),
               used=c in use,conversion="identity",note=descriptions.get(c,"label column")) for c in headers]
    rng=np.random.default_rng(RANDOM_STATE)
    positions=np.sort(rng.choice(int(entry.flow_rows),CFG["rows_per_dataset"],replace=False))
    counts: Counter=Counter()
    pieces=[]
    bot=name=="NF-BoT-IoT-v3"
    benign=[]
    offset=0
    cols=[*use,ORDER,"Label","Attack"]
    for chunk in pd.read_csv(path,usecols=cols,chunksize=100_000):
        assert chunk.Label.isin([0,1]).all() and chunk.Attack.notna().all() and chunk[ORDER].notna().all()
        counts.update(chunk.groupby(["Attack","Label"],dropna=False).size().to_dict())
        end=offset+len(chunk)
        lo,hi=positions.searchsorted([offset,end])
        if hi>lo:
            pieces.append(chunk.iloc[positions[lo:hi]-offset])
        if bot:
            benign.append(chunk[chunk.Label.eq(0)])
        offset=end
    assert offset==int(entry.flow_rows)
    frame=pd.concat(pieces).reset_index(drop=True)
    labels=frame.Label
    meta=pd.DataFrame({"order":frame[ORDER],"capture":"entire_capture","train_label":labels,"row_id":positions})
    return frame[use],meta,counts,info,path,(pd.concat(benign) if bot else pd.DataFrame())


def order_windows(meta: pd.DataFrame, name: str) -> dict:
    """Find fixed-length consecutive blocks in sorted test, without looking at labels."""
    width=CFG["window_size"]
    blocks=[]
    for _, group in meta.groupby("capture",sort=True):
        order=group.sort_values(["order","row_id"],kind="stable").index.to_numpy()
        blocks.extend(order[i:i+width] for i in range(0,len(order)-width+1,width))
    number=min(len(blocks),CFG["chronological_max_windows_per_dataset"])
    assert number
    select=np.floor((np.arange(number)+.5)*len(blocks)/number).astype(int)
    panel="row_order_sensitivity" if name=="ids2017" else "chronological"
    return {(panel,f"time#{i+1:02}"):blocks[idx] for i,idx in enumerate(select)}


def mix_windows(target: pd.DataFrame) -> dict:
    """Draw fixed-size mixtures with archived seed and no within-window duplicates."""
    rng=np.random.default_rng(RANDOM_STATE)
    width=CFG["window_size"]
    attack,benign=np.flatnonzero(target.attack),np.flatnonzero(~target.attack.to_numpy())
    windows={}
    for n in CFG["mixed_attack_counts"]:
        for j in range(1,CFG["mixed_repeats"]+1):
            ids=np.sort(np.r_[rng.choice(attack,n,replace=False),rng.choice(benign,width-n,replace=False)])
            assert len(np.unique(ids))==width and target.attack.iloc[ids].sum()==n
            windows["mixed",f"attack_{n:04}#{j:02}"]=ids
    return windows


def audit_one(name: str) -> None:
    """Write checked matrices and memberships for one dataset without fitting an IDS."""
    assert CFG["seed"]==RANDOM_STATE
    if name in CIC:
        x,meta,counts,features,path=cic_data(name)
        benign=pd.DataFrame()
    else:
        x,meta,counts,features,path,benign=net_data(name)
    assert len(x)==len(meta)==CFG["rows_per_dataset"]
    assert not set(x).intersection(CFG["cic_exclude"] + CFG["netflow_exclude"])
    assert not any(re.search(r"\b(port|timestamp|label|attack)\b",v.lower().replace("_"," ")) for v in x)
    part=chronological_split(meta.train_label,meta.order,meta.capture,seed=RANDOM_STATE)
    train=meta.iloc[part.train].copy()
    test=meta.iloc[part.test].reset_index(drop=True)
    joined=train.groupby(["capture","train_label"]).order.max().to_frame("train_end").join(
        test.groupby(["capture","train_label"]).order.min().rename("test_start")).dropna()
    assert joined.train_end.le(joined.test_start).all()
    assert not train.row_id.isin(test.row_id).any()
    test["attack"]=test.train_label.astype(str).str.casefold().ne("benign") if name in CIC[:2] else test.train_label.eq(1)
    test["origin"]="sample_test"
    target=x.iloc[part.test].reset_index(drop=True)
    windows=order_windows(test,name)
    if len(benign):
        ordered=benign.sort_values(ORDER,kind="stable")
        tail=ordered.iloc[round(.7*len(ordered)):]
        bound=train.loc[train.train_label.eq(0),"order"].max()
        extra=tail[tail[ORDER].gt(bound)&~tail.index.isin(meta.row_id)]
        assert not extra.index.isin(train.row_id).any()
        do_add=pd.DataFrame({"order":extra[ORDER],"capture":"entire_capture","train_label":0,
                             "row_id":extra.index,"attack":False,"origin":"full_benign_tail"})
        test=pd.concat([test,do_add],ignore_index=True)
        target=pd.concat([target,extra[list(x.columns)]],ignore_index=True)
    windows.update(mix_windows(test))
    rows=[]
    geometry=[]
    for (panel,key),ids in windows.items():
        group=test.iloc[ids]
        if panel!="mixed":
            assert group.capture.nunique()==1 and group.order.is_monotonic_increasing
            assert group.origin.eq("sample_test").all()
        assert not group.row_id.isin(train.row_id).any()
        rows.append(group[["row_id","order","capture","origin"]].assign(dataset=name,panel=panel,window_id=key,
                    position=np.arange(len(ids))))
        geometry.append(dict(dataset=name,panel=panel,window_id=key,n=len(group),n_attack=int(group.attack.sum()),
                             n_benign=int((~group.attack).sum()),extra=int(group.origin.eq("full_benign_tail").sum())))
    labels=[]
    for k,count in counts.items():
        raw,binary=k if isinstance(k,tuple) else (k,int(k.strip().casefold()!="benign"))
        if isinstance(k,tuple):
            assert binary==int(raw.strip().casefold()!="benign")
        if name=="ids2017":
            fitted=IDS2017_TO_SHARED.get(raw,"outside shared-seven")
        elif name=="ids2018":
            fitted=IDS2018_TO_SHARED[raw]
        else:
            fitted="Attack" if binary else "Benign"
        labels.append(dict(dataset=name,raw_value=raw,count=count,audit_family=family(raw),binary_class="Attack" if binary else "Benign",classifier_mapping=fitted,evidence="observed local file"))
    if name=="ids2017":
        labels.extend(dict(dataset=name,raw_value=k,count=None,audit_family=v,binary_class="Benign" if v=="BENIGN" else "Attack",
                           classifier_mapping=IDS2017_TO_SHARED.get(v,"outside shared-seven"),evidence="normalized raw vocabulary in repository; parquet labels already grouped")
                      for k,v in RAW_TO_MULTICLASS.items())
    pd.DataFrame(features).to_csv(WORK/f"{name}.features.csv",index=False)
    pd.DataFrame(labels).to_csv(WORK/f"{name}.labels.csv",index=False)
    pd.DataFrame(geometry).to_csv(WORK/f"{name}.geometry.csv",index=False)
    pd.concat(rows).to_csv(WORK/f"{name}.membership.csv.gz",index=False)
    pd.DataFrame([dict(dataset=name,file=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name,
                       sha256=sha(path),n_train=len(part.train),n_source_validation=len(part.test),n_mixed_pool=len(test),
                       n_features=len(x.columns),same_time_boundaries=int(joined.train_end.eq(joined.test_start).sum()))]).to_csv(
                       WORK/f"{name}.audit.csv",index=False)
    joblib.dump((x.iloc[part.train],train.train_label,x.iloc[part.test],test.train_label.iloc[:len(part.test)],
                 target,test.attack.to_numpy(),windows),WORK/f"{name}.cohort.joblib")


def collect() -> None:
    """Publish the audit evidence checked before opening step 2."""
    for suffix,final in (("features","feature_harmonization"),("labels","attack_label_mapping"),
                         ("geometry","window_geometry"),("audit","source_inputs")):
        pd.concat([pd.read_csv(WORK/f"{name}.{suffix}.csv") for name in DATASETS]).to_csv(OUT/f"{final}.csv",index=False)
    pd.concat([pd.read_csv(WORK/f"{name}.membership.csv.gz") for name in DATASETS]).to_csv(
        OUT/"window_membership.csv.gz",index=False)
    feature_path=OUT/"feature_harmonization.csv"
    feature_table=pd.read_csv(feature_path)
    listed=[]
    for name in CIC:
        if name=="cic_unsw_nb15":
            header=pd.read_csv(UNSW,nrows=0).columns
        else:
            path=loaders.IDS2017_PARQUET if name=="ids2017" else loaders.IDS2018_PARQUET
            header=ParquetFile(path).schema_arrow.names
        present=feature_table.loc[feature_table.dataset.eq(name),"source_column"]
        listed.extend(dict(dataset=name,source_column=col,canonical_column="",unit="metadata or unshared",
                           used=False,conversion="none",note="excluded from the common feature schema")
                      for col in header if col not in set(present))
    feature_table=pd.concat([feature_table,pd.DataFrame(listed)],ignore_index=True)
    feature_table.to_csv(feature_path,index=False)
    f=feature_table.query("used")
    for names in (CIC,NF):
        assert len({tuple(part.canonical_column.sort_values()) for key,part in f[f.dataset.isin(names)].groupby("dataset")})==1
    shap=pd.read_csv(BASE/"class_drift_all_models_v1/attributions.csv")
    summary=shap.groupby("model").agg(actual_min=("n_shap","min"),actual_max=("n_shap","max")).reset_index()
    protocol=json.loads((BASE/"class_drift_all_models_v1/protocol.json").read_text())
    summary["explainer"]=summary.model.map(protocol["explainers"])
    summary["background"]=summary.model.map({
        "logistic_regression":"256 train-only; independent",
        "mlp":"2 train-only; independent; 3 permutation cycles",
        "stacking":"2 train-only; independent; 3 permutation cycles",
        "catboost":"native path statistics, no explicit background",
    }).fillna("tree_path_dependent, no explicit background")
    summary.to_csv(OUT/"shap_3_2_audit.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=[*DATASETS,"collect"])
    opt=parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    collect() if opt.dataset=="collect" else audit_one(opt.dataset)
