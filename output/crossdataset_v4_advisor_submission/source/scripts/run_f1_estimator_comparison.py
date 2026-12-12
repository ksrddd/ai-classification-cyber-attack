"""Compare source-only Macro-F1 estimators on the development pair and UNSW."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_explanation_drift import (  # noqa: E402
    BENIGN, CONSTANT_F1_REFERENCE, WINDOW_COUNT, WINDOW_SAMPLE, Source,
    capture_windows, macro_f1, predict_probabilities, read_selected, read_windows, score_windows,
)
from scripts.run_unsw_holdout import TARGET, capture_metadata, feature_mapping, read_csv_positions  # noqa: E402
from src.config.constants import RANDOM_STATE  # noqa: E402
from src.crossdataset.labels import SHARED_CLASSES  # noqa: E402
from src.crossdataset.loaders import IDS2017_PARQUET, IDS2018_PARQUET  # noqa: E402
from src.crossdataset.schema import canonical_features, to_canonical  # noqa: E402

logger = logging.getLogger(__name__)
EPSILON = 1e-6
THRESHOLD = 0.5
ESTIMATORS = (
    "source_validation", "constant_0_5", "raw_probabilities", "sigmoid_calibration", "bbse",
)


def expected_macro_f1(tp: float, fp: float, fn: float, tn: float) -> float:
    """Compute fixed-two-label Macro-F1 from expected confusion cell counts."""
    attack_denominator = 2 * tp + fp + fn
    benign_denominator = 2 * tn + fp + fn
    return float(
        (tp / attack_denominator if attack_denominator else 0)
        + (tn / benign_denominator if benign_denominator else 0)
    )


def probability_estimate(probabilities: np.ndarray, predicted: np.ndarray) -> float:
    """Use probability-based expected counts while retaining the original hard decisions."""
    return expected_macro_f1(
        probabilities[predicted].sum(), (1 - probabilities[predicted]).sum(),
        probabilities[~predicted].sum(), (1 - probabilities[~predicted]).sum(),
    )


def label_shift_estimate(
    predicted_attack_rate: float, true_positive_rate: float, false_positive_rate: float,
) -> tuple[float | None, float | None]:
    """Estimate target prevalence and F1 with a source conditional confusion model."""
    separation = true_positive_rate - false_positive_rate
    if abs(separation) <= EPSILON:
        return None, None
    prevalence = float(np.clip((predicted_attack_rate - false_positive_rate) / separation, 0, 1))
    return prevalence, expected_macro_f1(
        prevalence * true_positive_rate, (1 - prevalence) * false_positive_rate,
        prevalence * (1 - true_positive_rate), (1 - prevalence) * (1 - false_positive_rate),
    )


def logit_feature(probabilities: np.ndarray) -> np.ndarray:
    """Map scalar probabilities to finite log-odds for sigmoid calibration."""
    return logit(np.clip(probabilities, EPSILON, 1 - EPSILON)).reshape(-1, 1)


@dataclass
class Reference:
    """Source-only calibration and conditional error measurements."""

    classifier: LogisticRegression
    macro_f1: float
    tpr: float
    fpr: float


def fit_reference(source: Source, benign_code: int) -> Reference:
    """Estimate calibration and conditional prediction rates from held-out source rows."""
    p = 1 - predict_probabilities(source, source.preprocessor.transform(source.x))[:, benign_code]
    truth = source.y != benign_code
    classifier = LogisticRegression(random_state=RANDOM_STATE).fit(logit_feature(p), truth)
    labels = p >= THRESHOLD
    return Reference(classifier, macro_f1(truth, labels), float(labels[truth].mean()),
                     float(labels[~truth].mean()))


def estimate_windows(
    source_name: str, target_name: str, p: np.ndarray, source: Reference,
    positions: np.ndarray, windows: dict[tuple[str, int], list[int]],
) -> pd.DataFrame:
    """Estimate each window's fixed-classifier score without destination labels."""
    calibrated = source.classifier.predict_proba(logit_feature(p))[:, 1]
    records = []
    for (capture, number), indices in windows.items():
        rows = np.searchsorted(positions, indices)
        predicted = p[rows] >= THRESHOLD
        prevalence, expected = label_shift_estimate(float(predicted.mean()), source.tpr, source.fpr)
        records.append({
            "source": source_name, "target": target_name, "capture": capture, "window": number,
            "n": len(rows), "predicted_attack_rate": float(predicted.mean()),
            "source_validation": source.macro_f1, "constant_0_5": CONSTANT_F1_REFERENCE,
            "raw_probabilities": probability_estimate(p[rows], predicted),
            "sigmoid_calibration": probability_estimate(calibrated[rows], predicted),
            "bbse": expected, "bbse_prevalence": prevalence,
        })
    return pd.DataFrame(records)


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    """Report MAE and signed errors by source, target and destination scope."""
    results = []
    for (source, target), frame in scored.groupby(["source", "target"]):
        mixed = frame[(frame.n_attack > 0) & (frame.n_benign > 0)]
        for scope, subset in (("all", frame), ("mixed", mixed)):
            for estimator in ESTIMATORS:
                errors = (subset[estimator] - subset.macro_f1).dropna()
                results.append({
                    "source": source, "target": target, "scope": scope, "estimator": estimator,
                    "n": len(errors), "mae": errors.abs().mean(), "mean_signed_error": errors.mean(),
                })
    return pd.DataFrame(results)


def main(argv: list[str] | None = None) -> int:
    """Run two development directions and two fixed UNSW follow-up directions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unsw", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--models-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    benign_code = int(LabelEncoder().fit(SHARED_CLASSES).transform([BENIGN])[0])
    sources = {}
    for name in ("ids2017", "ids2018"):
        info = joblib.load(args.cache / f"{name}.joblib", mmap_mode="r")
        fit = args.models_run / "checkpoints" / f"lightgbm_{RANDOM_STATE}" / f"{name}.joblib"
        source = Source(joblib.load(fit), info["preprocessor"], info["test"], info["y_test"],
                        info["features"])
        sources[name] = source, fit_reference(source, benign_code)

    scored, blind_frames = [], []
    targets = (("ids2017", IDS2017_PARQUET), ("ids2018", IDS2018_PARQUET), (TARGET, args.unsw))
    for target, path in targets:
        if target == TARGET:
            mapping = feature_mapping(path)
            timestamps = pd.read_csv(path, usecols=["Timestamp"])["Timestamp"]
            windows = capture_windows(capture_metadata(timestamps), WINDOW_COUNT, WINDOW_SAMPLE)
            positions = np.sort(np.concatenate(list(windows.values())))
            x = read_csv_positions(path, positions, list(mapping)).rename(columns=mapping)
            x = x[list(canonical_features())]
        else:
            file = ParquetFile(path)
            windows, _ = read_windows(file, target)
            positions = np.sort(np.concatenate(list(windows.values())))
            excluded = {"Label", "Timestamp", "_row_index", "source_file"}
            columns = [c for c in file.schema_arrow.names if c not in excluded]
            x = to_canonical(read_selected(file, positions, columns), target)

        per_source = []
        for name, (source, reference) in sources.items():
            if name == target:
                continue
            p = 1 - predict_probabilities(source, source.preprocessor.transform(x))[:, benign_code]
            frame = estimate_windows(name, target, p, reference, positions, windows)
            per_source.append((frame, p))
            blind_frames.append(frame)
        pd.concat(blind_frames, ignore_index=True).to_csv(args.output / "unlabeled_estimates.csv", index=False)
        labels = (read_csv_positions(path, positions, ["Label"]) if target == TARGET
                  else read_selected(file, positions, ["Label"]))["Label"]
        scored.extend(score_windows(f, p, labels, positions, windows) for f, p in per_source)
        logger.info("Scored %s (%d unique windows)", target, len(windows))

    results = pd.concat(scored, ignore_index=True)
    results.to_csv(args.output / "windows.csv", index=False)
    summarize(results).to_csv(args.output / "mae.csv", index=False)
    pd.DataFrame([{"source": name, "tpr": ref.tpr, "fpr": ref.fpr,
                   "sigmoid_slope": ref.classifier.coef_[0, 0],
                   "sigmoid_intercept": ref.classifier.intercept_[0]}
                  for name, (_, ref) in sources.items()]).to_csv(args.output / "source_calibration.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
