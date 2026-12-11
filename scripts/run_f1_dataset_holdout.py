"""Run an exploratory leave-one-dataset-out evaluation across three corpora."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_explanation_drift import (  # noqa: E402
    CPU_THREADS, MODEL, TRAINING_SAMPLE, Source, predict_probabilities,
    read_selected, read_windows, score_windows,
)
from scripts.run_f1_estimator_comparison import estimate_windows, fit_reference  # noqa: E402
from scripts.run_unsw_holdout import (  # noqa: E402
    TARGET, UNSW_LABELS, capture_metadata, feature_mapping, read_csv_positions,
)
from src.config.constants import RANDOM_STATE  # noqa: E402
from src.crossdataset.loaders import IDS2017_PARQUET, IDS2018_PARQUET  # noqa: E402
from src.crossdataset.schema import canonical_features, to_canonical  # noqa: E402
from src.crossdataset.splits import chronological_split  # noqa: E402
from src.ids2018.models import build_model  # noqa: E402
from src.ids2018.preprocessing import Ids2018Preprocessor  # noqa: E402

logger = logging.getLogger(__name__)
META_FEATURES = ("raw_probabilities", "sigmoid_calibration", "bbse", "predicted_attack_rate")
DATASETS = ("ids2017", "ids2018", TARGET)
BENIGN_CODE = 0
RIDGE_ALPHA = 1.0


def unsw_source(path: Path, reserved_positions: np.ndarray) -> Source:
    """Train binary UNSW source model without using the reserved target flows."""
    metadata = capture_metadata(pd.read_csv(path, usecols=["Timestamp"])["Timestamp"])
    eligible = metadata.index.difference(reserved_positions).to_numpy()
    rng = np.random.default_rng(RANDOM_STATE)
    positions = np.sort(rng.choice(eligible, size=TRAINING_SAMPLE, replace=False))
    selected = metadata.iloc[positions].reset_index(drop=True)
    del metadata
    mapping = feature_mapping(path)
    frame = read_csv_positions(path, positions, [*mapping, "Label"]).rename(columns=mapping)
    labels = frame.pop("Label").str.strip().str.casefold()
    if labels.isna().any() or set(labels) - UNSW_LABELS:
        raise ValueError("Unexpected label in UNSW source sample")
    y = labels.ne("benign").astype(int)
    names = list(canonical_features())
    x = frame[names]
    part = chronological_split(y, selected.order, selected.capture, seed=RANDOM_STATE)
    prep = Ids2018Preprocessor()
    model = build_model(MODEL).set_params(n_jobs=CPU_THREADS, verbosity=-1)
    model.fit(prep.fit_transform(x.iloc[part.train]), y.iloc[part.train])
    return Source(model, prep, x.iloc[part.test].reset_index(drop=True),
                  y.iloc[part.test].to_numpy(), names)


def score_unsw_transfers(source: Source) -> pd.DataFrame:
    """Use the fixed target windows for both UNSW-source transfer directions."""
    reference = fit_reference(source, BENIGN_CODE)
    scored = []
    for target, path in (("ids2017", IDS2017_PARQUET), ("ids2018", IDS2018_PARQUET)):
        file = ParquetFile(path)
        windows, _ = read_windows(file, target)
        positions = np.sort(np.concatenate(list(windows.values())))
        excluded = {"Label", "Timestamp", "_row_index", "source_file"}
        columns = [c for c in file.schema_arrow.names if c not in excluded]
        frame = to_canonical(read_selected(file, positions, columns), target)
        p = 1 - predict_probabilities(source, source.preprocessor.transform(frame))[:, BENIGN_CODE]
        estimate = estimate_windows(TARGET, target, p, reference, positions, windows)
        labels = read_selected(file, positions, ["Label"])["Label"]
        scored.append(score_windows(estimate, p, labels, positions, windows))
        logger.info("UNSW → %s scored %d windows", target, len(windows))
    return pd.concat(scored, ignore_index=True)


def dataset_fold(frame: pd.DataFrame, held_out: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exclude every direction involving the held-out dataset from fitting."""
    training = frame[frame.source.ne(held_out) & frame.target.ne(held_out)]
    testing = frame[frame.target.eq(held_out) & frame.source.ne(held_out)]
    if training.empty or testing.empty:
        raise ValueError(f"Missing source or target directions for {held_out}")
    return training, testing


def evaluate_folds(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit a fixed ridge regressor independently in each dataset holdout."""
    predictions, summaries = [], []
    for dataset in DATASETS:
        fit, test = dataset_fold(frame, dataset)
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        features = list(META_FEATURES)
        model.fit(fit[features], fit.macro_f1)
        test = test.assign(ridge=np.clip(model.predict(test[features]), 0, 1), n_fit=len(fit))
        predictions.append(test)
        for source, part in test.groupby("source"):
            for scope, selected in (
                ("all", part), ("mixed", part[(part.n_attack > 0) & (part.n_benign > 0)]),
            ):
                for estimator in ("ridge", "raw_probabilities", "source_validation", "constant_0_5"):
                    summaries.append({
                        "held_out_dataset": dataset, "source": source, "scope": scope,
                        "estimator": estimator, "n_fit": len(fit), "n_test": len(selected),
                        "mae": (selected[estimator] - selected.macro_f1).abs().mean(),
                    })
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(summaries)


def main(argv: list[str] | None = None) -> int:
    """Add two UNSW-source directions and evaluate the complete dataset matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unsw", type=Path, required=True)
    parser.add_argument("--unsw-holdout", type=Path, required=True)
    parser.add_argument("--existing", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    reserved = pd.read_csv(args.unsw_holdout / "sampled_positions.csv").csv_row.to_numpy()
    source = unsw_source(args.unsw, reserved)
    new = score_unsw_transfers(source)
    existing = pd.read_csv(args.existing / "windows.csv", float_precision="round_trip")
    scores = pd.concat([existing, new], ignore_index=True)
    predictions, summary = evaluate_folds(scores)
    predictions.to_csv(args.output / "windows.csv", index=False)
    summary.to_csv(args.output / "mae.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
