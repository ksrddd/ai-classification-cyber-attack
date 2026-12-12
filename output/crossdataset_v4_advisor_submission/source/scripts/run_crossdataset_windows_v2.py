"""Reproduce legacy IDS windows and evaluate fixed-prevalence test windows."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
from shap import TreeExplainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_explanation_drift import (
    DISTRIBUTION_SAMPLE, SHAP_SAMPLE, TOP_K, WINDOW_SAMPLE, Source,
    domain_auc, macro_f1, mmd_squared, predict_probabilities, rank_drift,
    read_selected, read_windows, sample_positions, shap_array,
)
from scripts.run_f1_dataset_holdout import BENIGN_CODE, DATASETS, unsw_source
from scripts.run_f1_estimator_comparison import (
    THRESHOLD, expected_macro_f1, fit_reference, label_shift_estimate, logit_feature,
)
from scripts.run_unsw_holdout import TARGET, feature_mapping, read_csv_positions
from scripts.shap_round2 import lean_parquet_reads
from src.config.constants import RANDOM_STATE
from src.crossdataset.loaders import IDS2017_PARQUET, IDS2018_PARQUET
from src.crossdataset.schema import canonical_features, to_canonical

BASE = ROOT / "results/crossdataset"
OUT = BASE / "f1_window_analysis_v2"
PARQUET = {"ids2017": IDS2017_PARQUET, "ids2018": IDS2018_PARQUET}
UNSW = ROOT.parents[1] / "CICFlowMeter_out.csv"
LEGACY_KEY = ["source", "target", "window_id"]
METRICS = ("macro_f1", "attack_recall", "fpr", "balanced_accuracy")
ATTACK_COUNTS = (100, 400, 1000, 1600)
WINDOWS_PER_LEVEL = 10
logger = logging.getLogger(__name__)


def ratio(numerator: float, denominator: float) -> float:
    """Return an undefined rate when the denominator is zero."""
    return float(numerator / denominator) if denominator else np.nan


def metrics(tp: float, fp: float, fn: float, tn: float) -> dict[str, float]:
    """Score actual or expected confusion counts with the same definitions."""
    recall = ratio(tp, tp + fn)
    fpr = ratio(fp, fp + tn)
    return dict(zip(METRICS, (expected_macro_f1(tp, fp, fn, tn), recall, fpr, (1 + recall - fpr) / 2),
                    strict=True))


def expected(probability: np.ndarray, decision: np.ndarray) -> dict[str, float]:
    """Estimate performance with soft labels and fixed classifier decisions."""
    return metrics(probability[decision].sum(), (1 - probability[decision]).sum(),
                   probability[~decision].sum(), (1 - probability[~decision]).sum())


def load_sources() -> dict[str, Source]:
    """Load the exact historical CIC checkpoints and reconstruct the UNSW source."""
    sources = {}
    for name, path in PARQUET.items():
        cache = joblib.load(BASE / f"_drift_seed_cache/{name}.joblib", mmap_mode="r")
        assert cache["input_mtime_ns"] == path.stat().st_mtime_ns
        assert cache["seed"] == RANDOM_STATE and cache["training_sample"] == 300_000
        folder = BASE / f"class_drift_all_models_v1/checkpoints/lightgbm_{RANDOM_STATE}"
        model = joblib.load(folder / f"{name}.joblib")
        assert model.random_state == RANDOM_STATE and len(cache["features"]) == 77
        sources[name] = Source(model, cache["preprocessor"], cache["test"], cache["y_test"], cache["features"])
    reserved = pd.read_csv(BASE / "unsw_holdout_v1/sampled_positions.csv").csv_row.to_numpy()
    sources[TARGET] = unsw_source(UNSW, reserved)
    return sources


def mixed_windows(truth: np.ndarray) -> dict[str, np.ndarray]:
    """Draw 40 reproducible windows whose composition is fixed by the plan."""
    rng = np.random.default_rng(RANDOM_STATE)
    attack, benign = np.flatnonzero(truth), np.flatnonzero(~truth)
    windows = {}
    for count in ATTACK_COUNTS:
        for index in range(1, WINDOWS_PER_LEVEL + 1):
            windows[f"attack_{count:04d}#{index:02d}"] = np.sort(np.concatenate((
                rng.choice(attack, count, replace=False),
                rng.choice(benign, WINDOW_SAMPLE - count, replace=False),
            )))
    return windows


def legacy_target(target: str) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """Reopen the archived 80 chronological windows at their original row positions."""
    if target == TARGET:
        from scripts.run_unsw_holdout import capture_metadata
        from scripts.run_explanation_drift import WINDOW_COUNT, capture_windows

        positions = pd.read_csv(BASE / "unsw_holdout_v1/sampled_positions.csv").csv_row.to_numpy()
        timestamps = pd.read_csv(UNSW, usecols=["Timestamp"]).Timestamp
        selected = capture_windows(capture_metadata(timestamps), WINDOW_COUNT, WINDOW_SAMPLE)
        np.testing.assert_array_equal(np.sort(np.concatenate(list(selected.values()))), positions)
        mapping = feature_mapping(UNSW)
        frame = read_csv_positions(UNSW, positions, [*mapping, "Label"]).rename(columns=mapping)
        labels = frame.pop("Label")
        frame = frame[list(canonical_features())]
    else:
        parquet = ParquetFile(PARQUET[target])
        selected, _ = read_windows(parquet, target)
        positions = np.sort(np.concatenate(list(selected.values())))
        excluded = {"Label", "Timestamp", "_row_index", "source_file"}
        cols = [c for c in parquet.schema_arrow.names if c not in excluded]
        frame = to_canonical(read_selected(parquet, positions, cols), target)
        labels = read_selected(parquet, positions, ["Label"]).Label
    assert labels.notna().all()
    truth = labels.str.strip().str.casefold().ne("benign").to_numpy()
    windows = {f"{capture}#{number}": np.searchsorted(positions, indices)
               for (capture, number), indices in selected.items()}
    return frame, truth, windows


class WindowScorer:
    """Prepare source-only estimates, then score target features and labels independently."""

    def __init__(self, source: Source) -> None:
        self.source = source
        self.calibration = fit_reference(source, BENIGN_CODE)
        source_x = source.preprocessor.transform(source.x)
        truth = source.y != BENIGN_CODE
        probability = 1 - predict_probabilities(source, source_x)[:, BENIGN_CODE]
        decision = probability >= THRESHOLD
        confidence = np.maximum(probability, 1 - probability)
        self.atc_threshold = np.quantile(confidence, 1 - np.mean(decision == truth))
        self.reference = source_x[sample_positions(len(source_x), DISTRIBUTION_SAMPLE)]
        self.explainer = TreeExplainer(source.model, feature_perturbation="tree_path_dependent")
        self.reference_profile = np.abs(self.shap(source_x[sample_positions(len(source_x), SHAP_SAMPLE)])).mean(0)
        blocks = [expected(y, pred) for y, pred in (
            (truth[i:i + WINDOW_SAMPLE], decision[i:i + WINDOW_SAMPLE])
            for i in range(0, len(truth), WINDOW_SAMPLE)
        )]
        self.baselines = pd.DataFrame(blocks).agg(["mean", "count"])

    def shap(self, x: np.ndarray) -> np.ndarray:
        """Extract Benign attributions or the equivalent single binary margin magnitude."""
        values = self.explainer.shap_values(x, check_additivity=False)
        return shap_array(values, *x.shape)[:, :, BENIGN_CODE]

    def score(self, frame: pd.DataFrame, truth: np.ndarray,
              windows: dict[str, np.ndarray], *, signal_cache: pd.DataFrame | None = None) -> pd.DataFrame:
        """Construct unlabeled predictors and evaluate the fixed set of outcomes."""
        x = self.source.preprocessor.transform(frame)
        p = 1 - predict_probabilities(self.source, x)[:, BENIGN_CODE]
        calibrated = self.calibration.classifier.predict_proba(logit_feature(p))[:, 1]
        records = []
        new = {key: indices for key, indices in windows.items()
               if signal_cache is None or key not in signal_cache.index}
        draw = {key: indices[sample_positions(len(indices), SHAP_SAMPLE)]
                for key, indices in new.items()}
        if draw:
            unique = np.unique(np.concatenate(list(draw.values())))
            shap_rows = self.shap(x[unique])
        for key, indices in windows.items():
            prob = p[indices]
            decision = prob >= THRESHOLD
            confidence = np.maximum(prob, 1 - prob)
            prev, _ = label_shift_estimate(decision.mean(), self.calibration.tpr, self.calibration.fpr)
            tpr, fpr = self.calibration.tpr, self.calibration.fpr
            estimates = {
                "raw": expected(prob, decision),
                "sigmoid": expected(calibrated[indices], decision),
                "bbse": dict.fromkeys(METRICS, np.nan) if prev is None else
                metrics(prev * tpr, (1 - prev) * fpr, prev * (1 - tpr), (1 - prev) * (1 - fpr)),
            }
            if key in new:
                sample = x[indices[sample_positions(len(indices), DISTRIBUTION_SAMPLE)]]
                profile = np.abs(shap_rows[np.searchsorted(unique, draw[key])]).mean(0)
                rho, jaccard = rank_drift(self.reference_profile, profile, TOP_K,
                                          self.source.preprocessor.feature_names)
                signals = {"mmd2": mmd_squared(self.reference, sample),
                           "domain_auc": domain_auc(self.reference, sample),
                           "shap_rank_dist": np.nan if rho is None else 1 - rho,
                           "shap_top10_dist": np.nan if jaccard is None else 1 - jaccard,
                           "mean_conf": confidence.mean(), "atc": (confidence >= self.atc_threshold).mean()}
            else:
                signals = signal_cache.loc[key].to_dict()
            y = truth[indices]
            actual = expected(y, decision)
            assert np.isclose(actual["macro_f1"], macro_f1(y, decision), atol=1e-12, rtol=0)
            records.append({
                "window_id": key, "n_flows": len(indices), "n_attack": y.sum(), "n_benign": (~y).sum(),
                "attack_prevalence": y.mean(), "pred_attack_rate": decision.mean(),
                "bbse_prevalence": prev, "source_pooled_macro_f1": self.calibration.macro_f1,
                "const05_macro_f1": .5, "soft_macro_f1": estimates["raw"]["macro_f1"],
                **signals, **{f"true_{metric}": value for metric, value in actual.items()},
                **{f"{estimator}_{metric}": value for estimator, values in estimates.items()
                   for metric, value in values.items()},
                **{f"baseline_{metric}": self.baselines.loc["mean", metric] for metric in METRICS},
            })
        return pd.DataFrame(records)


def prepare(parts: Path) -> None:
    """Persist fixed inputs so parallel workers can score one direction each."""
    sources = load_sources()
    members = []
    for target, source in sources.items():
        truth = source.y != BENIGN_CODE
        windows = mixed_windows(truth)
        joblib.dump(source, parts / f"{target}_source.joblib")
        joblib.dump((source.x, truth, windows), parts / f"{target}_mixed.joblib")
        joblib.dump(legacy_target(target), parts / f"{target}_legacy.joblib")
        for key, indices in windows.items():
            members.append(pd.DataFrame({"target": target, "window_id": key, "test_index": indices,
                                         "is_attack": truth[indices]}))
    pd.concat(members, ignore_index=True).to_csv(OUT / "mixed_membership.csv", index=False)


def run_direction(parts: Path, source: str, target: str) -> None:
    """Score and checkpoint each window family independently for one direction."""
    model = joblib.load(parts / f"{source}_source.joblib", mmap_mode="r")
    scorer = WindowScorer(model)
    by_direction = parts / f"{source}_to_{target}"
    by_direction.mkdir(exist_ok=True)
    scorer.baselines.T.reset_index(names="metric").assign(source=source).to_csv(
        by_direction / "baseline.csv", index=False,
    )
    for family in ("legacy", "mixed"):
        started = monotonic()
        data = joblib.load(parts / f"{target}_{family}.joblib", mmap_mode="r")
        logger.info("Scoring %s %s -> %s (%d windows)", family, source, target, len(data[2]))
        scores = scorer.score(*data).assign(source=source, target=target, family=family)
        scores["family_wall_seconds"] = monotonic() - started
        temporary = by_direction / f"{family}.csv.tmp"
        scores.to_csv(temporary, index=False)
        temporary.replace(by_direction / f"{family}.csv")
        logger.info("Finished %s %s -> %s", family, source, target)


def collect(parts: Path) -> None:
    """Assemble six completed directions and compare them to archived values."""
    directions = [parts / f"{source}_to_{target}" for source in DATASETS for target in DATASETS
                  if source != target]
    results = [
        pd.read_csv(directory / f"{family}.csv", float_precision="round_trip")
        for directory in directions for family in ("legacy", "mixed")
    ]
    scores = pd.concat(results, ignore_index=True)
    timings = scores.groupby(["source", "target", "family"], as_index=False).family_wall_seconds.first()
    timings.to_csv(OUT / "direction_timings.csv", index=False)
    scores.drop(columns="family_wall_seconds").to_csv(OUT / "window_predictions.csv", index=False)
    baselines = [pd.read_csv(directory / "baseline.csv") for directory in directions]
    pd.concat(baselines, ignore_index=True).drop_duplicates().to_csv(OUT / "source_baselines.csv", index=False)
    audit = pd.read_csv(BASE / "window_audit_v2/windows.csv")
    check = scores.query("family == 'legacy'").merge(audit, on=LEGACY_KEY, validate="one_to_one",
                                                    suffixes=("_v2", "_v1"))
    assert len(check) == 160
    columns = [(c + "_v2", c + "_v1") for c in ("n_flows", "n_attack", "n_benign", "true_macro_f1",
               "pred_attack_rate", "domain_auc", "mmd2", "mean_conf", "atc", "shap_rank_dist", "shap_top10_dist")]
    columns += [(f"true_{name}", name) for name in ("attack_recall", "fpr", "balanced_accuracy")]
    columns += [(f"{name}_macro_f1", f"est_{name}") for name in ("raw", "sigmoid", "bbse")]
    diffs = []
    for (source, target), direction in check.groupby(["source", "target"]):
        for left, right in columns:
            both = direction[[left, right]].dropna()
            error = (both[left] - both[right]).abs()
            diffs.append({"source": source, "target": target, "field_v2": left, "field_v1": right,
                          "n": len(both), "max_abs_difference": error.max(),
                          "n_different_at_1e_12": error.gt(1e-12).sum(),
                          "n_v1_missing": direction[right].isna().sum(),
                          "n_v2_missing": direction[left].isna().sum()})
    pd.DataFrame(diffs).to_csv(OUT / "legacy_reproduction.csv", index=False)


def main() -> None:
    """Prepare, score, or collect the window runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--direction", nargs=2, choices=DATASETS, metavar="DATASET")
    mode.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        args.parts.mkdir(parents=True, exist_ok=True)
        lean_parquet_reads()
        prepare(args.parts)
    elif args.direction:
        source, target = args.direction
        if source == target:
            parser.error("a direction must have distinct source and target datasets")
        run_direction(args.parts, source, target)
    else:
        collect(args.parts)


if __name__ == "__main__":
    main()
