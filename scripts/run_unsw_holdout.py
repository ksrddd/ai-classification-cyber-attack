"""Score the frozen Macro-F1 pilot on the CICFlowMeter export of UNSW-NB15."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_explanation_drift import (  # noqa: E402
    BENIGN,
    CPU_THREADS,
    TRAINING_SAMPLE,
    WINDOW_COUNT,
    WINDOW_SAMPLE,
    capture_windows,
    compute_window_signals,
    fit_source,
    score_windows,
    summarize_pilot,
)
from scripts.shap_round2 import lean_parquet_reads  # noqa: E402
from src.config.constants import RANDOM_STATE  # noqa: E402
from src.crossdataset.labels import SHARED_CLASSES  # noqa: E402
from src.crossdataset.schema import canonical_features  # noqa: E402

logger = logging.getLogger(__name__)
TARGET = "cic_unsw_nb15"
CSV_CHUNK_SIZE = 100_000
CAPTURE_GAP = pd.Timedelta(days=1)
UNSW_LABELS = frozenset({
    "benign", "analysis", "backdoor", "dos", "exploits", "fuzzers", "generic",
    "reconnaissance", "shellcode", "worms",
})
UNSW_ALIASES = {
    "Dst Port": "Destination Port",
    "Total Fwd Packet": "Total Fwd Packets",
    "Total Bwd packets": "Total Backward Packets",
    "Total Length of Fwd Packet": "Total Length of Fwd Packets",
    "Total Length of Bwd Packet": "Total Length of Bwd Packets",
    "Packet Length Min": "Min Packet Length",
    "Packet Length Max": "Max Packet Length",
    "CWR Flag Count": "CWE Flag Count",
    "Fwd Segment Size Avg": "Avg Fwd Segment Size",
    "Bwd Segment Size Avg": "Avg Bwd Segment Size",
    "Fwd Bytes/Bulk Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Packet/Bulk Avg": "Fwd Avg Packets/Bulk",
    "Fwd Bulk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Bytes/Bulk Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Packet/Bulk Avg": "Bwd Avg Packets/Bulk",
    "Bwd Bulk Rate Avg": "Bwd Avg Bulk Rate",
    "FWD Init Win Bytes": "Init_Win_bytes_forward",
    "Bwd Init Win Bytes": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
}


def capture_metadata(timestamps: pd.Series) -> pd.DataFrame:
    """Group observations into recording sessions separated by at least a day."""
    order = pd.to_datetime(timestamps, format="%d/%m/%Y %I:%M:%S %p")
    unique = pd.Series(order.unique()).sort_values().reset_index(drop=True)
    starts = unique.where(unique.diff().ge(CAPTURE_GAP)).ffill().fillna(unique.iloc[0])
    by_timestamp = pd.Series(starts.dt.strftime("%Y-%m-%d").to_numpy(), index=unique)
    return pd.DataFrame({"capture": order.map(by_timestamp), "order": order})


def read_csv_positions(
    path: Path, positions: np.ndarray, columns: list[str], chunksize: int = CSV_CHUNK_SIZE,
) -> pd.DataFrame:
    """Return projected CSV columns at sorted positions, streaming through the file."""
    pieces = []
    offset = 0
    for frame in pd.read_csv(path, usecols=columns, chunksize=chunksize):
        end = offset + len(frame)
        start_idx, end_idx = np.searchsorted(positions, [offset, end])
        if end_idx > start_idx:
            pieces.append(frame.iloc[positions[start_idx:end_idx] - offset])
        offset = end
        if offset > positions[-1]:
            break
    if offset <= positions[-1]:
        raise ValueError("Target CSV ended before its last sampled row")
    return pd.concat(pieces, ignore_index=True)


def feature_mapping(path: Path) -> dict[str, str]:
    """Require a one-to-one mapping for the complete development schema."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream))
    wanted = set(canonical_features())
    mapping = {column: UNSW_ALIASES.get(column, column) for column in columns
               if UNSW_ALIASES.get(column, column) in wanted}
    if len(mapping) != len(wanted) or set(mapping.values()) != wanted:
        raise ValueError(f"Incomplete or ambiguous UNSW features: {sorted(wanted - set(mapping.values()))}")
    return mapping


def file_sha256(path: Path) -> str:
    """Hash the input artifact without interpreting any CSV values."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Refit development models and score UNSW only after freezing target signals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    mapping = feature_mapping(args.input)
    timestamps = pd.read_csv(args.input, usecols=["Timestamp"])["Timestamp"]
    metadata = capture_metadata(timestamps)
    if metadata.isna().any().any():
        raise ValueError("Missing timestamp or session assignment in UNSW data")
    windows = capture_windows(metadata, WINDOW_COUNT, WINDOW_SAMPLE)
    capture_stats = metadata.groupby("capture").order.agg(["size", "min", "max"])
    del timestamps, metadata
    positions = np.sort(np.concatenate(list(windows.values())))
    ordered = list(canonical_features())
    canonical = read_csv_positions(args.input, positions, list(mapping)).rename(columns=mapping)[ordered]
    if not np.isfinite(canonical.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite UNSW values in selected frozen-model inputs")
    logger.info("Verified %d features and sampled %d rows across %d windows",
                len(ordered), len(positions), len(windows))

    pa.set_cpu_count(CPU_THREADS)
    lean_parquet_reads()
    encoder = LabelEncoder().fit(SHARED_CLASSES)
    benign_code = int(encoder.transform([BENIGN])[0])
    signals = []
    for name in ("ids2017", "ids2018"):
        source = fit_source(name, TRAINING_SAMPLE, encoder)
        signals.append(compute_window_signals(
            source, name, TARGET, benign_code, canonical, positions, windows,
        ))
        logger.info("%s target signals complete", name)
        del source

    pd.concat([signal for signal, _ in signals], ignore_index=True).to_csv(
        args.output / "unlabeled_signals.csv", index=False,
    )
    labels = read_csv_positions(args.input, positions, ["Label"])["Label"]
    unexpected = set(labels.dropna().str.strip().str.casefold()) - UNSW_LABELS
    if labels.isna().any() or unexpected:
        raise ValueError(f"Missing or undocumented UNSW labels: {sorted(unexpected)}")
    scored = pd.concat([score_windows(f, p, labels, positions, windows) for f, p in signals],
                       ignore_index=True)
    correlations, errors = summarize_pilot(scored)
    scored.to_csv(args.output / "windows.csv", index=False)
    correlations.to_csv(args.output / "correlations.csv", index=False)
    errors.to_csv(args.output / "mae.csv", index=False)
    capture_stats.to_csv(args.output / "captures.csv")
    pd.DataFrame({"csv_row": positions}).to_csv(args.output / "sampled_positions.csv", index=False)
    manifest = {
        "target_file": args.input.name, "sha256": file_sha256(args.input),
        "input_bytes": args.input.stat().st_size, "n_target_rows": int(capture_stats["size"].sum()),
        "capture_gap_hours": CAPTURE_GAP.total_seconds() / 3600,
        "n_unique_target_windows": len(windows), "n_unique_sampled_target_flows": len(positions),
        "windows_per_capture": WINDOW_COUNT, "max_rows_per_window": WINDOW_SAMPLE,
        "training_sample_per_corpus": TRAINING_SAMPLE, "random_state": RANDOM_STATE,
        "feature_mapping": mapping,
    }
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
