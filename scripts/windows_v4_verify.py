"""Reconstruct v4 ordered windows using raw metadata, without fitting a model."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_testbed_loto_v4 import (
    BASE, CFG, INVENTORY, ORDER, OUT, UNSW, mix_windows, order_windows,
)
from scripts.run_explanation_drift import metadata_for_capture_dates
from scripts.run_unsw_holdout import capture_metadata
from src.config.constants import RANDOM_STATE
from src.crossdataset.labels import IDS2017_TO_SHARED, IDS2018_TO_SHARED
from src.crossdataset.sampling import sample
from src.crossdataset.splits import chronological_split

DEST = BASE / "testbed_loto_v4_verification" / "tables"
LOGGER = logging.getLogger(__name__)


def metadata(name: str, path: Path) -> tuple[pd.DataFrame, dict, pd.Series]:
    """Repeat v4's cohort selection, projecting only the fields needed for audit."""
    size = CFG["rows_per_dataset"]
    rng = np.random.default_rng(RANDOM_STATE)
    exclusions = dict(invalid_capture_date=0, unmapped_label=0, reserved_positions=0)
    if name == "cic_unsw_nb15":
        fields = pd.read_csv(path, usecols=["Timestamp", "Label"])
        meta = capture_metadata(fields.Timestamp)
        meta = meta.assign(
            order=meta.order.astype("datetime64[ns]").astype("int64"),
            train_label=fields.Label.str.strip().str.casefold().ne("benign").astype(int),
            row_id=meta.index,
        )
        reserved = pd.read_csv(BASE / "unsw_holdout_v1/sampled_positions.csv").csv_row
        eligible = meta.index.difference(reserved)
        exclusions["reserved_positions"] = len(meta) - len(eligible)
        picked = np.sort(rng.choice(eligible.to_numpy(), size, replace=False))
        return meta.loc[picked].reset_index(drop=True), exclusions, pd.Series(dtype="int64")
    if name in ("ids2017", "ids2018"):
        is17 = name == "ids2017"
        columns = ["Label", "_row_index", "source_file"] if is17 else ["Label", "Timestamp"]
        fields = ParquetFile(path).read(columns=columns).to_pandas()
        if is17:
            meta = pd.DataFrame({"order": fields._row_index, "capture": fields.source_file})
        else:
            files = json.loads(path.with_suffix(".meta.json").read_text())["rows_kept_per_file"]
            meta = metadata_for_capture_dates(fields.Timestamp, list(files))
            meta["order"] = meta.order.astype("datetime64[ns]").astype("int64")
        exclusions["invalid_capture_date"] = len(fields) - len(meta)
        labels = fields.Label.astype(str).map(IDS2017_TO_SHARED if is17 else IDS2018_TO_SHARED)
        eligible = meta.assign(train_label=labels, row_id=meta.index).dropna(subset=["train_label"])
        exclusions["unmapped_label"] = len(meta) - len(eligible)
        return sample(eligible, "train_label", target=size, seed=RANDOM_STATE), exclusions, pd.Series(dtype="int64")

    inventory = pd.read_csv(INVENTORY).set_index("dataset").loc[name]
    positions = np.sort(rng.choice(int(inventory.flow_rows), size, replace=False))
    pieces = []
    benign = []
    offset = 0
    for chunk in pd.read_csv(path, usecols=[ORDER, "Label"], chunksize=100_000):
        end = offset + len(chunk)
        first, last = positions.searchsorted([offset, end])
        if last > first:
            pieces.append(chunk.iloc[positions[first:last] - offset])
        if name == "NF-BoT-IoT-v3":
            benign.append(chunk.loc[chunk.Label.eq(0), ORDER])
        offset = end
    assert offset == int(inventory.flow_rows)
    fields = pd.concat(pieces, ignore_index=True)
    benign_order = pd.concat(benign) if benign else pd.Series(dtype="int64")
    return pd.DataFrame(dict(order=fields[ORDER], capture="entire_capture",
                             train_label=fields.Label, row_id=positions)), exclusions, benign_order


def verify_mixed(
    test: pd.DataFrame,
    train: pd.DataFrame,
    cohort: pd.DataFrame,
    benign_order: pd.Series,
    archive: pd.DataFrame,
    geometry: pd.DataFrame,
    name: str,
    expected_pool_size: int,
) -> list[dict]:
    """Replay the frozen mixed sampler on metadata and match each saved row."""
    if not benign_order.empty:
        ordered = benign_order.sort_values(kind="stable")
        tail = ordered.iloc[round(.7 * len(ordered)):]
        last_train_benign = train.loc[~train.attack, "order"].max()
        extra = tail[tail.gt(last_train_benign) & ~tail.index.isin(cohort.row_id)]
        test = pd.concat([test, pd.DataFrame({
            "order": extra, "capture": "entire_capture", "row_id": extra.index,
            "attack": False, "origin": "full_benign_tail",
        })], ignore_index=True)
    assert len(test) == expected_pool_size
    windows = mix_windows(test)
    assert len(archive) == len(windows) * CFG["window_size"]
    checked = []
    for (panel, window_id), indices in windows.items():
        block = test.iloc[indices]
        expected = archive[archive.window_id.eq(window_id)].sort_values("position")
        for column in ("row_id", "order", "capture", "origin"):
            np.testing.assert_array_equal(expected[column], block[column])
        np.testing.assert_array_equal(expected.position, np.arange(len(block)))
        assert not block.row_id.isin(train.row_id).any()
        stats = geometry.loc[name, panel, window_id]
        n_attack = int(block.attack.sum())
        n_benign = len(block) - n_attack
        extra_rows = int(block.origin.eq("full_benign_tail").sum())
        assert (len(block), n_attack, n_benign, extra_rows) == (stats.n, stats.n_attack, stats.n_benign, stats.extra)
        checked.append(dict(dataset=name, panel=panel, window_id=window_id, n=len(block),
                            n_attack=n_attack, n_benign=n_benign, benign_tail_rows=extra_rows))
    return checked


def main() -> None:
    """Audit the saved ordered and mixed membership against the original data."""
    DEST.mkdir(parents=True, exist_ok=True)
    members = pd.read_csv(OUT / "window_membership.csv.gz")
    geometry = pd.read_csv(OUT / "window_geometry.csv").set_index(["dataset", "panel", "window_id"])
    datasets, captures, candidates, selected, mixed_checks = [], [], [], [], []
    for row in pd.read_csv(OUT / "source_inputs.csv").itertuples(index=False):
        name = row.dataset
        path = UNSW if name == "cic_unsw_nb15" else ROOT / row.file
        with path.open("rb") as handle:
            file_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        assert file_hash == row.sha256, f"Input hash mismatch: {name}"
        LOGGER.info("Checking windows for %s", name)
        meta, exclusions, benign_order = metadata(name, path)
        meta["attack"] = (meta.train_label.str.casefold().ne("benign")
                          if name in ("ids2017", "ids2018") else meta.train_label.eq(1))
        split = chronological_split(meta.train_label, meta.order, meta.capture, seed=RANDOM_STATE)
        train = meta.iloc[split.train]
        test = meta.iloc[split.test].reset_index(drop=True).assign(origin="sample_test")
        assert len(train) == row.n_train and len(test) == row.n_source_validation
        assert not test.row_id.isin(train.row_id).any()
        windows = order_windows(test, name)
        panel = next(iter(windows))[0]
        archive = members[members.dataset.eq(name) & members.panel.eq(panel)]
        assert len(archive) == CFG["window_size"] * len(windows)
        width = CFG["window_size"]
        selected_blocks = {int(indices[0]): window_id for (_, window_id), indices in windows.items()}
        global_index = 0
        for capture, pool in test.groupby("capture", sort=True):
            order = pool.sort_values(["order", "row_id"], kind="stable")
            n_blocks, remainder = divmod(len(order), width)
            train_capture = train[train.capture.eq(capture)]
            global_end = train_capture.order.max()
            chosen = 0
            for local in range(n_blocks):
                block = order.iloc[local * width:(local + 1) * width]
                window_id = selected_blocks.get(int(block.index[0]))
                if window_id:
                    expected = archive[archive.window_id.eq(window_id)].sort_values("position")
                    for col in ("row_id", "order", "capture", "origin"):
                        np.testing.assert_array_equal(expected[col], block[col])
                    np.testing.assert_array_equal(expected.position, np.arange(width))
                    np.testing.assert_array_equal(windows[panel, window_id], block.index)
                    stats = geometry.loc[name, panel, window_id]
                    attack = block.attack
                    assert int(attack.sum()) == stats.n_attack and int((~attack).sum()) == stats.n_benign
                    selected.append(dict(dataset=name, panel=panel, window_id=window_id,
                                         capture=capture, global_index=global_index,
                                         n_attack=stats.n_attack, n_benign=stats.n_benign,
                                         n_before_latest_train=int(block.order.lt(global_end).sum())))
                    chosen += 1
                candidates.append(dict(dataset=name, panel=panel, capture=capture,
                                       block_index_capture=local, block_index_dataset=global_index,
                                       start_order=block.order.iloc[0], end_order=block.order.iloc[-1],
                                       first_row_id=block.row_id.iloc[0], last_row_id=block.row_id.iloc[-1],
                                       window_id=window_id, status="selected" if window_id else "spacing_limit"))
                global_index += 1
            captures.append(dict(dataset=name, panel=panel, capture=capture, test_rows=len(order),
                                 eligible=n_blocks, used=chosen, skipped=n_blocks - chosen,
                                 remainder_rows=remainder, n_before_latest_train=int(order.order.lt(global_end).sum())))
        subset = pd.DataFrame(captures).query("dataset == @name")
        summary = subset[["eligible", "used", "skipped", "remainder_rows", "n_before_latest_train"]].sum().to_dict()
        assert summary["eligible"] * width + summary["remainder_rows"] == len(test)
        assert summary["used"] == len(windows)
        datasets.append(dict(dataset=name, panel=panel, test_rows=len(test), n_captures=len(subset),
                             **summary, **exclusions, sha256=file_hash, same_time_boundaries=row.same_time_boundaries))
        mixed_archive = members[members.dataset.eq(name) & members.panel.eq("mixed")]
        mixed_checks.extend(verify_mixed(
            test, train, meta, benign_order, mixed_archive, geometry, name, row.n_mixed_pool,
        ))
    for name, table in (("window_selection", datasets), ("window_selection_by_capture", captures),
                        ("window_candidates", candidates), ("ordered_membership_check", selected),
                        ("mixed_membership_check", mixed_checks)):
        pd.DataFrame(table).to_csv(DEST / f"{name}.csv", index=False, na_rep="N/A")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
