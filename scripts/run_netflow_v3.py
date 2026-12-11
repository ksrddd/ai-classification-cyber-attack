"""Score the preregistered twelve NetFlow directions with fixed source models."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import permutations
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_crossdataset_windows_v2 import ATTACK_COUNTS, BASE, WINDOWS_PER_LEVEL, WindowScorer, mixed_windows
from scripts.run_explanation_drift import CPU_THREADS, MODEL, TRAINING_SAMPLE, WINDOW_COUNT, WINDOW_SAMPLE, Source
from src.config.constants import RANDOM_STATE
from src.crossdataset.splits import chronological_split
from src.ids2018.models import build_model
from src.ids2018.preprocessing import Ids2018Preprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = BASE / "netflow_experiment_v3"
INVENTORY = BASE / "dataset_inventory_v3/netflow_v3_inventory.csv"
DATASETS = ("NF-BoT-IoT-v3", "NF-CSE-CIC-IDS2018-v3", "NF-ToN-IoT-v3", "NF-UNSW-NB15-v3")
ORDER = "FLOW_START_MILLISECONDS"
EXCLUDE = {ORDER, "FLOW_END_MILLISECONDS", "IPV4_SRC_ADDR", "IPV4_DST_ADDR",
           "L4_SRC_PORT", "L4_DST_PORT", "DNS_QUERY_ID", "Label", "Attack"}


def prepare(dataset: str, stage: Path) -> None:
    """Verify the source, sample positions and fit a binary IDS on chronological train rows."""
    info = pd.read_csv(INVENTORY).set_index("dataset").loc[dataset]
    path = ROOT / info.local_path
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha1").hexdigest() == info.sha1
    header = list(pd.read_csv(path, nrows=0).columns)
    features = [col for col in header if col not in EXCLUDE]
    assert len(features)==46
    rng = np.random.default_rng(RANDOM_STATE)
    wanted = np.sort(rng.choice(int(info.flow_rows), TRAINING_SAMPLE, replace=False))
    offset = 0
    selected = []
    counts: Counter = Counter()
    for chunk in pd.read_csv(path, usecols=[*features, ORDER, "Label", "Attack"], chunksize=100_000):
        assert chunk.Label.isin([0, 1]).all() and chunk.Attack.notna().all()
        counts.update(chunk.loc[chunk.Label.eq(1),"Attack"].value_counts().to_dict())
        end = offset + len(chunk)
        lo, hi = wanted.searchsorted([offset,end])
        if hi>lo:
            selected.append(chunk.iloc[wanted[lo:hi]-offset])
        offset = end
    assert offset==info.flow_rows
    sample = pd.concat(selected,ignore_index=True).assign(csv_row=wanted)
    assert len(sample)==TRAINING_SAMPLE and sample[ORDER].notna().all()
    part = chronological_split(sample.Label, sample[ORDER], seed=RANDOM_STATE)
    for label in [0,1]:
        assert sample.iloc[part.train].loc[lambda x:x.Label.eq(label),ORDER].max() <= (
            sample.iloc[part.test].loc[lambda x:x.Label.eq(label),ORDER].min())
    train = sample.iloc[part.train]
    test = sample.iloc[part.test].sort_values(ORDER,kind="stable").reset_index(drop=True)
    prep = Ids2018Preprocessor()
    model = build_model(MODEL).set_params(n_jobs=CPU_THREADS,verbosity=-1)
    model.fit(prep.fit_transform(train[features]),train.Label)
    truth = test.Label.to_numpy(dtype=bool)
    legacy = {f"time#{i}":np.sort(rng.choice(block,WINDOW_SAMPLE,replace=False))
              for i,block in enumerate(np.array_split(np.arange(len(test)), WINDOW_COUNT),1)}
    n_attack, n_benign = int(truth.sum()), int((~truth).sum())
    feasible=[n for n in ATTACK_COUNTS if n<=n_attack and WINDOW_SAMPLE-n<=n_benign]
    if len(feasible)==len(ATTACK_COUNTS):
        mixed=mixed_windows(truth)
    else:
        attack, benign = np.flatnonzero(truth), np.flatnonzero(~truth)
        mixed_rng=np.random.default_rng(RANDOM_STATE)
        mixed={f"attack_{n:04d}#{i:02d}":np.sort(np.concatenate((
                   mixed_rng.choice(attack,n,replace=False),
                   mixed_rng.choice(benign,WINDOW_SAMPLE-n,replace=False))))
               for n in feasible for i in range(1,WINDOWS_PER_LEVEL+1)}
    source = Source(model,prep,test[features],test.Label.to_numpy(),features)
    daily = test.assign(day=pd.to_datetime(test[ORDER],unit="ms",utc=True).dt.strftime("%Y-%m-%d"))
    daily = daily.groupby("day").Label.agg(n_flows="size",n_attack="sum").reset_index()
    daily["attack_prevalence"] = daily.n_attack / daily.n_flows
    daily.assign(dataset=dataset).to_csv(stage/f"{dataset}.daily.csv",index=False)
    pd.DataFrame({"dataset":dataset,"attack_class":list(counts),"rows":list(counts.values())}).to_csv(
        stage/f"{dataset}.classes.csv",index=False)
    pd.DataFrame([dict(dataset=dataset,train_rows=len(train),test_rows=len(test),test_attack=truth.sum(),
                       extracted_features=len(features),fitted_features=len(prep.feature_names),
                       seed=model.random_state,mixed_levels="|".join(map(str,feasible)))]).to_csv(stage/f"{dataset}.split.csv", index=False)
    frames=[]
    for family, windows in (("legacy",legacy),("mixed",mixed)):
        for window, idx in windows.items():
            frames.append(pd.DataFrame({"dataset":dataset,"family":family,"window_id":window,
                                        "csv_row":test.csv_row.to_numpy()[idx],"is_attack":truth[idx]}))
    pd.concat(frames,ignore_index=True).to_csv(stage/f"{dataset}.members.csv",index=False)
    temp=stage/f"{dataset}.tmp"
    joblib.dump((source, legacy, mixed),temp)
    temp.replace(stage/f"{dataset}.joblib")


def score(source: str, target: str, stage: Path) -> None:
    """Reuse source calibration and deliver both types of target windows in one checkpoint."""
    fitted,_,_=joblib.load(stage/f"{source}.joblib",mmap_mode="r")
    evaluation,legacy,mixed=joblib.load(stage/f"{target}.joblib",mmap_mode="r")
    scorer=WindowScorer(fitted)
    rows=[]
    for family, windows in (("legacy",legacy),("mixed",mixed)):
        if windows:
            rows.append(scorer.score(evaluation.x,evaluation.y.astype(bool),windows).assign(
                source=source,target=target,family=family))
    prefix=f"{source}__{target}"
    tmp=stage/f"{prefix}.tmp"
    pd.concat(rows,ignore_index=True).to_csv(tmp,index=False)
    tmp.replace(stage/f"{prefix}.windows.csv")


def collect(stage: Path) -> None:
    """Validate all scored directions and enumerate class overlap for NetFlow."""
    for suffix, final in (("daily","daily_test"),("classes","attack_classes"),("split","splits"),
                          ("members","window_membership")):
        pd.concat([pd.read_csv(stage/f"{name}.{suffix}.csv") for name in DATASETS],ignore_index=True).to_csv(
            OUT/f"{final}.csv",index=False)
    windows=pd.concat([pd.read_csv(stage/f"{a}__{b}.windows.csv") for a,b in permutations(DATASETS,2)],
                      ignore_index=True)
    splits=pd.read_csv(OUT/"splits.csv")
    membership=pd.read_csv(OUT/"window_membership.csv")
    mixtures=membership.query("family=='mixed'").assign(
        level=lambda df:df.window_id.str.extract(r"attack_(\d+)",expand=False).astype(int))
    levels=mixtures.groupby("dataset")["level"].agg(lambda x:"|".join(map(str,sorted(x.unique()))))
    splits["mixed_levels"]=splits.dataset.map(levels)
    splits.to_csv(OUT/"splits.csv",index=False)
    assert len(windows)==48+3*WINDOWS_PER_LEVEL*sum(v.count("|")+1 for v in levels)
    assert windows.query("family=='legacy'").groupby(["source","target"]).size().eq(4).all()
    assert windows.query("family=='mixed'").groupby(["source","target","n_attack"]).size().eq(10).all()
    windows.to_csv(OUT/"netflow_windows.csv",index=False)
    counts=pd.read_csv(OUT/"attack_classes.csv")
    counts["canonical"]=counts.attack_class.str.lower().str.replace(r"[^a-z0-9]+","",regex=True)
    labels=counts.groupby("dataset").canonical.agg(set)
    pairs=[dict(source=a,target=b,n_shared=len(labels[a]&labels[b]),classes="|".join(sorted(labels[a]&labels[b])))
           for a,b in permutations(DATASETS,2)]
    pd.DataFrame(pairs).to_csv(OUT/"class_overlap.csv",index=False)


def main() -> None:
    """Run one reproducible, independently timed stage."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",type=Path)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",choices=DATASETS)
    mode.add_argument("--direction",nargs=2,choices=DATASETS)
    mode.add_argument("--collect",action="store_true")
    args=parser.parse_args()
    args.stage.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if args.prepare:
        prepare(args.prepare,args.stage)
    elif args.direction:
        score(*args.direction,args.stage)
    else:
        collect(args.stage)


if __name__=="__main__":
    main()
