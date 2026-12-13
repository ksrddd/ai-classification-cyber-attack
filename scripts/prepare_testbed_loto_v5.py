"""Rebuild v4 membership and prepare timestamp-partitioned offline IDS cohorts."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile

from scripts.audit_testbed_loto_v4 import OUT as V4, UNSW, WORK as V4_CACHE, order_windows
from scripts.run_explanation_drift import metadata_for_capture_dates, read_selected
from scripts.run_testbed_loto_v4 import CFG, CIC, DATASETS
from scripts.run_unsw_holdout import read_csv_positions
from scripts.windows_v4_verify import metadata
from src.config.constants import RANDOM_STATE
from src.crossdataset.labels import IDS2018_TO_SHARED
from src.crossdataset.schema import IDS2018_TO_CANONICAL
from src.crossdataset.splits import chronological_split

ROOT = Path(__file__).resolve().parents[1]
OUT = V4.with_name("testbed_loto_v5")
CACHE = V4_CACHE.with_name(OUT.name)
CONFIG_PATH = ROOT / "configs/crossdataset_testbed_loto_v5.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
ARCHIVE = V4.with_name("testbed_loto_v4_verification")
STRICT = CONFIG["strict_roles"]
LOGGER = logging.getLogger(__name__)


def digest(path: Path) -> str:
    """Return the SHA-256 of the file on disk."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def legacy_cache(dataset: str) -> Path:
    """Use the archived v4 cache or the isolated reproduction under v5."""
    if all((V4_CACHE / f"{dataset}.{kind}.joblib").is_file() for kind in ("cohort", "model")):
        return V4_CACHE
    return CACHE / "reproduced_v4"


def rebuild_v4_if_needed(dataset: str) -> None:
    """Regenerate unavailable v4 cache files without writing into v4."""
    from scripts import audit_testbed_loto_v4 as audit_v4
    from scripts import run_testbed_loto_v4 as run_v4

    path = legacy_cache(dataset)
    if path == V4_CACHE:
        return
    path.mkdir(parents=True, exist_ok=True)
    audit_v4.WORK = run_v4.WORK = path
    audit_v4.audit_one(dataset)
    run_v4.fit_source(dataset)


def freeze(stage: str) -> None:
    """Hash referenced v4 evidence and compare with its published manifests."""
    evidence = {}
    for directory, manifest, base in (
        (V4, V4 / "SHA256SUMS.txt", ROOT),
        (ARCHIVE, ARCHIVE / "submission/SHA256SUMS_submission.txt", ARCHIVE / "submission"),
    ):
        for line in manifest.read_text().splitlines():
            expected, relative = line.split(maxsplit=1)
            evidence[base / relative.strip()] = expected
        for path in directory.rglob("*"):
            if path.is_file():
                evidence.setdefault(path, None)
    for path in [*V4_CACHE.glob("*.cohort.joblib"), *V4_CACHE.glob("*.model.joblib")]:
        evidence[path] = None
    for name in ("audit_testbed_loto_v4", "run_testbed_loto_v4", "evaluate_testbed_loto_v4",
                 "analyze_v4_verify", "windows_v4_verify"):
        evidence[ROOT / "scripts" / f"{name}.py"] = None
    for path in (
        ROOT / "configs/crossdataset_testbed_loto_v4.json",
        ROOT / "results/crossdataset/unsw_holdout_v1/sampled_positions.csv",
        ROOT / "results/crossdataset/dataset_inventory_v3/netflow_v3_inventory.csv",
        ROOT / "data/ids2018/cicids2018_clean.meta.json",
    ):
        evidence[path] = None
    frame = pd.DataFrame([
        dict(file=str(path.relative_to(ROOT)), expected=expected, sha256=digest(path))
        for path, expected in sorted(evidence.items())
    ])
    frame["matches_published"] = frame.sha256.eq(frame.expected).where(frame.expected.notna())
    frame.to_csv(OUT / f"v4_{stage}_sha256.csv", index=False)
    assert frame.matches_published.dropna().all()
    assert digest(V4 / "config.json") == CONFIG["v4_config_sha256"]
    assert (V4 / "source_commit.txt").read_text().strip() == CONFIG["v4_commit"]
    if stage == "after":
        pd.testing.assert_frame_equal(
            pd.read_csv(OUT / "v4_before_sha256.csv"),
            pd.read_csv(OUT / "v4_after_sha256.csv"),
        )


def make_windows(pool: pd.DataFrame, order: str) -> tuple[dict, pd.DataFrame]:
    """Tile complete disjoint windows and inventory each capture's incomplete tail."""
    windows, counts = {}, []
    width = CFG["window_size"]
    for capture, frame in pool.groupby("capture", sort=True, observed=True):
        ids = frame.sort_values([order, "row_id"], kind="stable").index.to_numpy()
        blocks, remainder = divmod(len(ids), width)
        for block in range(blocks):
            start = block * width
            windows[f"block#{len(windows) + 1:03}"] = ids[start:start + width]
        counts.append(dict(capture=capture, pool_rows=len(ids), candidate=blocks + bool(remainder),
                           eligible=blocks, used=blocks, excluded_incomplete=int(bool(remainder)),
                           remainder_rows=remainder))
    return windows, pd.DataFrame(counts)


def export_windows(
    dataset: str, protocol: str, partition: str, meta: pd.DataFrame, windows: dict,
) -> pd.DataFrame:
    """Record window ordering and the row membership without attaching labels."""
    rows = []
    fields = [col for col in ("row_id", "capture", "order", "finish") if col in meta]
    for key, members in windows.items():
        rows.append(meta.loc[members, fields].assign(dataset=dataset, protocol=protocol,
                    partition=partition, window_id=key, position=np.arange(len(members))))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=[*fields, "dataset", "protocol", "partition", "window_id", "position"])


def validate_original(
    dataset: str, test: pd.DataFrame, windows: dict,
) -> tuple[dict, str]:
    """Verify every old chronological membership before reusing the frozen source."""
    originals = order_windows(test, dataset)
    panel = next(iter(originals))[0]
    archived = pd.read_csv(V4 / "window_membership.csv.gz").query(
        "dataset == @dataset and panel == @panel")
    new_members = export_windows(dataset, "v4_original", "evaluation", test,
                                 {key: ids for (_, key), ids in originals.items()})
    for column in ("row_id", "order", "capture", "position", "window_id"):
        np.testing.assert_array_equal(new_members[column], archived[column])
    lookup = {ids[0]: key for key, ids in windows.items()}
    mapping = {old: lookup[ids[0]] for (_, old), ids in originals.items()}
    for (_, old), ids in originals.items():
        np.testing.assert_array_equal(ids, windows[mapping[old]])
    return mapping, panel


def strict_cohort(
    dataset: str, path: Path, features: pd.DataFrame, meta: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Get time intervals and features for the label-independent strict cohort."""
    if dataset == "ids2018":
        file = ParquetFile(path)
        times = file.read(columns=["Timestamp"]).column("Timestamp").to_pandas()
        captures = json.loads(path.with_suffix(".meta.json").read_text())["rows_kept_per_file"]
        dated = metadata_for_capture_dates(times, list(captures))
        chosen = np.sort(np.random.default_rng(RANDOM_STATE).choice(
            dated.index.to_numpy(), CFG["rows_per_dataset"], replace=False))
        names = [col for col, canonical in IDS2018_TO_CANONICAL.items() if canonical in features]
        selected = read_selected(file, chosen, [*names, "Label"])
        meta = dated.loc[chosen].reset_index(drop=True).assign(row_id=chosen)
        meta["order"] = meta.order.astype("datetime64[ns]").astype("int64")
        meta["train_label"] = selected.pop("Label").map(IDS2018_TO_SHARED)
        assert meta.train_label.notna().all()
        features = selected.rename(columns=IDS2018_TO_CANONICAL)[features.columns]
    else:
        meta = meta.copy()
    if dataset in CIC:
        duration = features["Flow Duration"].to_numpy(dtype=float)
        valid = np.isfinite(duration) & (duration >= 0)
        meta["finish"] = meta.order
        meta.loc[valid, "finish"] += (np.ceil(duration[valid] * 1000).astype("int64")
                                      + CONFIG["cic_time_resolution_ns"])
    else:
        ends = read_csv_positions(path, meta.row_id.to_numpy(), ["FLOW_END_MILLISECONDS"])
        valid = ends.FLOW_END_MILLISECONDS.notna().to_numpy()
        meta["finish"] = ends.FLOW_END_MILLISECONDS.fillna(0).astype("int64").to_numpy()
        valid = valid & meta.finish.ge(meta.order).to_numpy()
    meta["valid_clock"] = valid
    return features, meta


def strict_split(dataset: str, meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign roles by capture time with whole timestamp ties and purged crossings."""
    meta = meta.assign(partition="invalid_clock")
    audit = []
    for capture, group in meta.groupby("capture", sort=True, observed=True):
        valid = group[group.valid_clock]
        if valid.empty:
            audit.append(dict(dataset=dataset, capture=capture, partition="invalid_clock",
                              rows=len(group), time_basis="unavailable"))
            continue
        starts = np.sort(valid.order.to_numpy())
        cuts = starts[np.floor(len(starts) * np.asarray(CONFIG["strict_cut_quantiles"])).astype(int)]
        bins = np.searchsorted(cuts, valid.order, side="right")
        crossing = valid.finish.to_numpy() >= np.r_[cuts, np.iinfo(np.int64).max][bins]
        meta.loc[valid.index, "partition"] = np.where(crossing, "crosses_cutoff",
                                                      np.asarray(STRICT)[bins])
        last_end = None
        for role in [*STRICT, "crosses_cutoff", "invalid_clock"]:
            part = meta.loc[group.index].loc[lambda rows: rows.partition.eq(role)]
            comparable = role in STRICT and len(part) > 0
            passes = last_end < part.order.min() if comparable and last_end is not None else None
            if passes is not None:
                assert passes
            audit.append(dict(dataset=dataset, capture=capture, partition=role, rows=len(part),
                              earliest_start=int(part.order.min()) if len(part) else None,
                              latest_finish=int(part.finish.max()) if len(part) else None,
                              previous_nonempty_finish=last_end if role in STRICT else None,
                              passes_strict_time=passes, cut_fit_cal=int(cuts[0]),
                              cut_cal_ridge=int(cuts[1]), cut_ridge_eval=int(cuts[2]),
                              row_overlap=0,
                              time_basis="local_ns_start_plus_duration_plus_resolution"
                              if dataset in CIC else "native_ms_flow_start_and_end"))
            if comparable:
                last_end = int(part.finish.max())
    for column in ("earliest_start", "latest_finish", "previous_nonempty_finish",
                   "cut_fit_cal", "cut_cal_ridge", "cut_ridge_eval"):
        for row in audit:
            row[column] = str(row[column]) if row.get(column) is not None else ""
    assert meta.row_id.is_unique
    return meta, pd.DataFrame(audit)


def prepare(dataset: str) -> None:
    """Build verifiable v4 candidates, strict partitions and their manifests."""
    row = pd.read_csv(V4 / "source_inputs.csv").set_index("dataset").loc[dataset]
    path = UNSW if dataset == "cic_unsw_nb15" else ROOT / row.file
    actual_hash = digest(path)
    assert actual_hash == row.sha256
    pd.DataFrame([dict(dataset=dataset, file=row.file, expected_sha256=row.sha256,
                       actual_sha256=actual_hash)]).to_csv(CACHE / f"{dataset}.input.csv", index=False)
    meta, exclusions, _ = metadata(dataset, path)
    split = chronological_split(meta.train_label, meta.order, meta.capture, RANDOM_STATE)
    train = meta.iloc[split.train]
    test = meta.iloc[split.test].reset_index(drop=True)
    x, y, ref, ref_y, _, _, _ = joblib.load(legacy_cache(dataset) / f"{dataset}.cohort.joblib", mmap_mode="r")
    np.testing.assert_array_equal(y.to_numpy(), train.train_label.to_numpy())
    np.testing.assert_array_equal(ref_y.to_numpy(), test.train_label.to_numpy())
    assert not train.row_id.isin(test.row_id).any()
    full, counts = make_windows(test, "order")
    mapping, panel = validate_original(dataset, test, full)
    v4_members = export_windows(dataset, "v4_full", "evaluation", test, full)
    v4_members["v4_window_id"] = v4_members.window_id.map({new: old for old, new in mapping.items()})
    members = [v4_members]
    selected = v4_members.dropna(subset=["v4_window_id"]).groupby("capture").v4_window_id.nunique()
    counts = [counts.assign(dataset=dataset, protocol="v4_full", partition="evaluation",
                            panel=panel, selected_v4=lambda df: df.capture.map(selected).fillna(0).astype(int),
                            **exclusions)]
    audit = []
    for capture, test_group in test.groupby("capture", observed=True):
        fit_group = train[train.capture.eq(capture)]
        fit_end = fit_group.order.max()
        audit.append(dict(dataset=dataset, capture=capture, n_fit=len(fit_group),
                          n_validation_evaluation=len(test_group), fit_min=fit_group.order.min(),
                          fit_max=fit_end, validation_min=test_group.order.min(),
                          validation_max=test_group.order.max(),
                          validation_before_fit_end=int(test_group.order.lt(fit_end).sum()),
                          validation_equal_fit_end=int(test_group.order.eq(fit_end).sum()),
                          row_overlap=0, time_basis="row_index" if dataset == "ids2017"
                          else ("local_ns_start" if dataset in CIC else "native_ms_flow_start")))
    pd.DataFrame(audit).to_csv(CACHE / f"{dataset}.v4_audit.csv", index=False)
    v4_rows = meta[["row_id", "capture", "order"]].copy()
    v4_rows["partition"] = "source_validation_and_evaluation"
    v4_rows.loc[train.index, "partition"] = "classifier_fit"
    v4_rows.assign(dataset=dataset).to_csv(CACHE / f"{dataset}.v4_rows.csv.gz", index=False)

    joblib.dump((ref.reset_index(drop=True), test.train_label, full, mapping, panel),
                CACHE / f"{dataset}.v4_eval.joblib")
    if dataset != "ids2017":
        same = pd.concat([x.set_axis(train.index), ref.set_axis(meta.index[split.test])]).sort_index()
        features, interval_meta = strict_cohort(dataset, path, same, meta)
        intervals, strict_audit = strict_split(dataset, interval_meta)
        strict_audit.to_csv(CACHE / f"{dataset}.strict_audit.csv", index=False)
        intervals.drop(columns="train_label").assign(dataset=dataset).to_csv(
            CACHE / f"{dataset}.strict_rows.csv.gz", index=False)
        windows_by_role = {}
        for role in ("ridge_fit", "evaluation"):
            windows, count = make_windows(intervals[intervals.partition.eq(role)], "finish")
            windows_by_role[role] = windows
            members.append(export_windows(dataset, "strict_temporal", role, intervals, windows).astype({"finish": "Int64"}))
            counts.append(count.assign(dataset=dataset, protocol="strict_temporal", partition=role,
                                       panel="chronological"))
        joblib.dump((features, intervals, windows_by_role), CACHE / f"{dataset}.strict.joblib")
    pd.concat(counts, ignore_index=True).to_csv(CACHE / f"{dataset}.coverage.csv", index=False)
    pd.concat(members, ignore_index=True).to_csv(
        CACHE / f"{dataset}.window_membership.csv.gz", index=False)
    LOGGER.info("Prepared %s", dataset)


def main() -> None:
    """Dispatch auditable input preparation without writing to the v4 directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("before", "after", *DATASETS))
    stage = parser.parse_args().stage
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if stage in ("before", "after"):
        freeze(stage)
    else:
        rebuild_v4_if_needed(stage)
        prepare(stage)


if __name__ == "__main__":
    main()
