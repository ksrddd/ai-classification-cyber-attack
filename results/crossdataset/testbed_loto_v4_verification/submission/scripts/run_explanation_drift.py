"""Run classwise explanation drift and a two-corpus, label-free transfer pilot."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from lightgbm import LGBMClassifier
from pyarrow.parquet import ParquetFile
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.shap_importance import explain, shap_array  # noqa: E402
from shap import TreeExplainer  # noqa: E402
from src.config.constants import RANDOM_STATE  # noqa: E402
from src.crossdataset.labels import SHARED_CLASSES  # noqa: E402
from src.crossdataset.loaders import IDS2017_PARQUET, IDS2018_PARQUET  # noqa: E402
from src.crossdataset.loaders import load_ids2017, load_ids2018  # noqa: E402
from src.crossdataset.schema import to_canonical  # noqa: E402
from src.crossdataset.splits import chronological_split  # noqa: E402
from src.ids2018.models import build_model  # noqa: E402
from src.ids2018.preprocessing import Ids2018Preprocessor  # noqa: E402

logger = logging.getLogger(__name__)

MODEL = "lightgbm"
TRAINING_SAMPLE = 300_000
WINDOW_COUNT = 4
WINDOW_SAMPLE = 2_000
SHAP_SAMPLE = 500
DISTRIBUTION_SAMPLE = 512
TOP_K = 10
MIN_RECALL_SUPPORT = 30
CPU_THREADS = 4
BENIGN = "Benign"
CONSTANT_F1_REFERENCE = 0.5
SIGNALS = (
    "mean_confidence", "atc", "mmd_squared", "domain_auc",
    "shap_rank_distance", "shap_top_k_distance", "soft_macro_f1",
)


@dataclass
class Source:
    """Fitted source model and untouched within-corpus reference rows."""

    model: BaseEstimator
    preprocessor: Ids2018Preprocessor
    x: pd.DataFrame
    y: np.ndarray
    feature_names: list[str]


def capture_windows(
    metadata: pd.DataFrame, window_count: int, sample_size: int,
) -> dict[tuple[str, int], list[int]]:
    """Choose up to sample_size rows per equal-flow capture window, without labels."""
    rng = np.random.default_rng(RANDOM_STATE)
    windows = {}
    for capture, group in metadata.groupby("capture", sort=True):
        ordered = group.sort_values("order", kind="stable").index.to_numpy()
        for number, rows in enumerate(np.array_split(ordered, min(window_count, len(ordered))), 1):
            selected = rng.choice(rows, size=min(sample_size, len(rows)), replace=False)
            windows[(capture, number)] = np.sort(selected).tolist()
    return windows


def rank_drift(
    left: np.ndarray, right: np.ndarray, top_k: int,
    names: list[str] | None = None,
) -> tuple[float | None, float | None]:
    """Rank correlation and top-k overlap, undefined for constant profiles."""
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None, None
    left_top = set(top_features(left, top_k, names))
    right_top = set(top_features(right, top_k, names))
    return float(spearmanr(left, right).statistic), len(left_top & right_top) / len(left_top | right_top)


def top_features(profile: np.ndarray, count: int, names: list[str] | None = None) -> list[str] | list[int]:
    """Rank positive attributions, breaking exact ties by feature name or index."""
    identifiers = np.arange(len(profile)) if names is None else np.asarray(names)
    order = np.lexsort((identifiers, -profile))
    return identifiers[order[profile[order] > 0][:count]].tolist()


def soft_macro_f1(probabilities: np.ndarray) -> float:
    """Plug in expected confusion counts from attack probabilities and hard predictions."""
    attack = probabilities >= 0.5
    tp, fp = probabilities[attack].sum(), (1 - probabilities[attack]).sum()
    fn, tn = probabilities[~attack].sum(), (1 - probabilities[~attack]).sum()
    attack_denominator, benign_denominator = 2 * tp + fp + fn, 2 * tn + fp + fn
    return float(
        (tp / attack_denominator if attack_denominator else 0)
        + (tn / benign_denominator if benign_denominator else 0)
    )


def sample_positions(size: int, limit: int) -> np.ndarray:
    """Draw a repeatable uniform sample without replacement."""
    return np.random.default_rng(RANDOM_STATE).choice(size, size=min(size, limit), replace=False)


def fit_source(name: str, sample: int, encoder: LabelEncoder) -> Source:
    """Fit one model and a train-only preprocessor using the existing protocol."""
    loader = load_ids2017 if name == "ids2017" else load_ids2018
    corpus = loader(target=sample, seed=RANDOM_STATE)
    part = chronological_split(corpus.y, corpus.order_key, corpus.group, seed=RANDOM_STATE)
    preprocessor = Ids2018Preprocessor()
    x_train = preprocessor.fit_transform(corpus.X.iloc[part.train])
    y_train = encoder.transform(corpus.y.iloc[part.train])
    model = build_model(MODEL).set_params(n_jobs=CPU_THREADS, verbosity=-1)
    model.fit(x_train, y_train)
    names = corpus.X.columns.to_list()
    x = corpus.X.iloc[part.test].reset_index(drop=True)
    y = encoder.transform(corpus.y.iloc[part.test])
    logger.info("%s fitted with %s train and %s reference flows", name, len(y_train), len(y))
    return Source(model, preprocessor, x, y, names)


def read_selected(file: ParquetFile, rows: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Read a sorted, unique set of Parquet positions in bounded memory."""
    pieces = []
    offset = 0
    for batch in file.iter_batches(columns=columns):
        end = offset + batch.num_rows
        start_idx, end_idx = np.searchsorted(rows, [offset, end])
        if end_idx > start_idx:
            pieces.append(batch.take(rows[start_idx:end_idx] - offset).to_pandas())
        offset = end
        if offset > rows[-1]:
            break
    return pd.concat(pieces, ignore_index=True)


def metadata_for_capture_dates(timestamps: pd.Series, filenames: list[str]) -> pd.DataFrame:
    """Keep only dates documented by the 2018 capture metadata."""
    order = pd.to_datetime(timestamps, format="mixed", dayfirst=True, errors="coerce")
    days = pd.to_datetime(filenames, format="%m-%d-%Y.csv")
    capture = order.dt.normalize()
    keep = capture.isin(days)
    return pd.DataFrame({
        "capture": capture[keep].dt.strftime("%Y-%m-%d"), "order": order[keep],
    })


def read_windows(
    file: ParquetFile, dataset: str,
) -> tuple[dict[tuple[str, int], list[int]], int]:
    """Read capture metadata only and fix membership for the pilot."""
    if dataset == "ids2017":
        metadata = file.read(columns=["source_file", "_row_index"]).to_pandas()
        metadata.columns = ["capture", "order"]
    else:
        sidecar = IDS2018_PARQUET.with_suffix(".meta.json")
        filenames = json.loads(sidecar.read_text(encoding="utf-8"))["rows_kept_per_file"]
        timestamps = file.read(columns=["Timestamp"]).column("Timestamp").to_pandas()
        metadata = metadata_for_capture_dates(timestamps, list(filenames))
    excluded = file.metadata.num_rows - len(metadata)
    logger.info("%s pilot: excluded %s flows outside documented capture dates", dataset, excluded)
    return capture_windows(metadata, WINDOW_COUNT, WINDOW_SAMPLE), excluded


def compute_class_drift(
    sources: dict[str, Source], encoder: LabelEncoder, *, model_name: str = MODEL,
    shap_sample: int = SHAP_SAMPLE, explain_rows: Callable = explain,
    backgrounds: dict[str, np.ndarray] | None = None, batch_shap: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare independently fitted class explanations on true-class reference flows."""
    profiles = {}
    for dataset, source in sources.items():
        background = (source.preprocessor.transform(source.x.iloc[:shap_sample])
                      if backgrounds is None else backgrounds[dataset])
        cohorts = []
        for code in range(len(encoder.classes_)):
            indices = np.flatnonzero(source.y == code)
            cohorts.append(indices[sample_positions(len(indices), shap_sample)])
        batches = [source.preprocessor.transform(source.x.iloc[rows]) for rows in cohorts]
        if batch_shap:
            offsets = np.cumsum([len(rows) for rows in cohorts])[:-1]
            values = np.split(explain_rows(source.model, model_name, background,
                                           np.concatenate(batches)), offsets)
        else:
            values = [explain_rows(source.model, model_name, background, batch) for batch in batches]
        for code, (name, rows, attribution) in enumerate(zip(encoder.classes_, cohorts, values, strict=True)):
            fitted_profile = pd.Series(
                np.abs(attribution[:, :, code]).mean(axis=0), index=source.preprocessor.feature_names,
            )
            profile = fitted_profile.reindex(source.feature_names, fill_value=0).to_numpy()
            profiles[(dataset, name)] = (profile, len(rows))

    drift_records, rank_records = [], []
    for source_name, target_name in (("ids2017", "ids2018"), ("ids2018", "ids2017")):
        source, target = sources[source_name], sources[target_name]
        transferred = predict_probabilities(source, source.preprocessor.transform(target.x)).argmax(axis=1)
        within = predict_probabilities(target, target.preprocessor.transform(target.x)).argmax(axis=1)
        transfer_recall = recall_score(target.y, transferred, labels=range(len(encoder.classes_)),
                                       average=None, zero_division=0)
        within_recall = recall_score(target.y, within, labels=range(len(encoder.classes_)),
                                     average=None, zero_division=0)
        for code, name in enumerate(encoder.classes_):
            left, n_left = profiles[(source_name, name)]
            right, n_right = profiles[(target_name, name)]
            rho, jaccard = rank_drift(left, right, TOP_K, source.feature_names)
            support = int(np.sum(target.y == code))
            drift_records.append({
                "source": source_name, "target": target_name, "class": name,
                "source_shap_n": n_left, "target_shap_n": n_right, "target_support": support,
                "shap_spearman": rho, "shap_top_10_jaccard": jaccard,
                "within_recall": within_recall[code], "transfer_recall": transfer_recall[code],
                "recall_drop": within_recall[code] - transfer_recall[code],
                "support_at_least_30": support >= MIN_RECALL_SUPPORT,
                "source_top_10": " | ".join(top_features(left, TOP_K, source.feature_names)),
                "target_top_10": " | ".join(top_features(right, TOP_K, source.feature_names)),
            })
    for (dataset, name), (profile, count) in profiles.items():
        for feature, magnitude in zip(sources[dataset].feature_names, profile, strict=True):
            rank_records.append({
                "dataset": dataset, "class": name, "feature": feature,
                "mean_abs_shap": magnitude, "n_shap": count,
            })
    return pd.DataFrame(drift_records), pd.DataFrame(rank_records)


def predict_probabilities(source: Source, x: np.ndarray) -> np.ndarray:
    """Reuse LightGBM's fitted feature names for sklearn-compatible prediction."""
    if isinstance(source.model, LGBMClassifier):
        return source.model.predict_proba(pd.DataFrame(x, columns=source.model.feature_name_))
    return source.model.predict_proba(x)


def mmd_squared(source: np.ndarray, target: np.ndarray) -> float:
    """Biased RBF MMD² using the median positive pooled squared distance."""
    distances = pdist(np.concatenate((source, target)), metric="sqeuclidean")
    positive = distances[distances > 0]
    if not len(positive):
        return 0.0
    scale = float(np.median(positive))
    xx = np.exp(-cdist(source, source, "sqeuclidean") / scale).mean()
    yy = np.exp(-cdist(target, target, "sqeuclidean") / scale).mean()
    xy = np.exp(-cdist(source, target, "sqeuclidean") / scale).mean()
    return float(max(0.0, xx + yy - 2 * xy))


def domain_auc(source: np.ndarray, target: np.ndarray) -> float | None:
    """AUC for held-out origin prediction using equal counts from both samples."""
    size = min(len(source), len(target))
    if size < 2:
        return None
    x = np.concatenate((source[:size], target[:size]))
    origin = np.repeat([0, 1], size)
    x_train, x_test, y_train, y_test = train_test_split(
        x, origin, test_size=0.3, stratify=origin, random_state=RANDOM_STATE,
    )
    model = LGBMClassifier(n_estimators=50, num_leaves=15, n_jobs=CPU_THREADS,
                           random_state=RANDOM_STATE, verbosity=-1)
    names = [f"feature_{index}" for index in range(x.shape[1])]
    model.fit(pd.DataFrame(x_train, columns=names), y_train)
    return float(roc_auc_score(y_test, model.predict_proba(pd.DataFrame(x_test, columns=names))[:, 1]))


def macro_f1(truth: np.ndarray, predicted: np.ndarray) -> float:
    """Score over the fixed binary label set, even for single-label windows."""
    return float(f1_score(truth, predicted, labels=[False, True], average="macro", zero_division=0))


def compute_window_signals(
    source: Source, source_name: str, target_name: str, benign_code: int,
    canonical: pd.DataFrame, positions: np.ndarray, windows: dict[tuple[str, int], list[int]],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute window signals and row-level attack probabilities from features only."""
    target_x = source.preprocessor.transform(canonical)

    source_x = source.preprocessor.transform(source.x)
    source_prob = 1 - predict_probabilities(source, source_x)[:, benign_code]
    baseline = macro_f1(source.y != benign_code, source_prob >= 0.5)
    atc_threshold = float(np.quantile(np.maximum(source_prob, 1 - source_prob), 1 - np.mean(
        (source_prob >= 0.5) == (source.y != benign_code)
    )))
    reference = source_x[sample_positions(len(source_x), DISTRIBUTION_SAMPLE)]
    explainer = TreeExplainer(source.model, feature_perturbation="tree_path_dependent")

    def profile(x: np.ndarray) -> np.ndarray:
        rows = x[sample_positions(len(x), SHAP_SAMPLE)]
        values = explainer.shap_values(rows, check_additivity=False)
        return np.abs(shap_array(values, *rows.shape)[:, :, benign_code]).mean(axis=0)

    reference_profile = profile(source_x)
    probabilities = 1 - predict_probabilities(source, target_x)[:, benign_code]
    records = []
    for (capture, number), indices in windows.items():
        selection = np.searchsorted(positions, indices)
        x, p = target_x[selection], probabilities[selection]
        confidence = np.maximum(p, 1 - p)
        sample = x[sample_positions(len(x), DISTRIBUTION_SAMPLE)]
        rho, jaccard = rank_drift(reference_profile, profile(x), TOP_K, source.preprocessor.feature_names)
        records.append({
            "source": source_name, "target": target_name, "capture": capture, "window": number,
            "n": len(x), "source_f1_baseline": baseline, "atc_threshold": atc_threshold,
            "mean_confidence": float(confidence.mean()), "atc": float(np.mean(confidence >= atc_threshold)),
            "mmd_squared": mmd_squared(reference, sample), "domain_auc": domain_auc(reference, sample),
            "shap_rank_distance": None if rho is None else 1 - rho,
            "shap_top_k_distance": None if jaccard is None else 1 - jaccard,
            "soft_macro_f1": soft_macro_f1(p),
        })

    return pd.DataFrame(records), probabilities


def score_windows(
    signals: pd.DataFrame, probabilities: np.ndarray, labels: pd.Series, positions: np.ndarray,
    windows: dict[tuple[str, int], list[int]],
) -> pd.DataFrame:
    """Join label-derived scores to previously calculated window signals."""
    if len(labels) != len(positions) or labels.isna().any():
        raise ValueError("Missing labels or misaligned target evaluation rows")
    truth = labels.str.strip().str.casefold().ne("benign").to_numpy()
    scores = []
    for indices in windows.values():
        selection = np.searchsorted(positions, indices)
        y = truth[selection]
        scores.append({
            "n_attack": int(y.sum()), "n_benign": int((~y).sum()),
            "macro_f1": macro_f1(y, probabilities[selection] >= 0.5),
        })
    return signals.join(pd.DataFrame(scores, index=signals.index))


def compute_pilot(
    source: Source, source_name: str, target_name: str, benign_code: int,
) -> tuple[pd.DataFrame, int]:
    """Compute all target predictors before reading the target Label column."""
    file = ParquetFile(IDS2017_PARQUET if target_name == "ids2017" else IDS2018_PARQUET)
    windows, excluded = read_windows(file, target_name)
    positions = np.sort(np.concatenate(list(windows.values())))
    exclude = {"Label", "Timestamp", "_row_index", "source_file"}
    features = read_selected(file, positions, [c for c in file.schema_arrow.names if c not in exclude])
    canonical = to_canonical(features, target_name)
    signals, probabilities = compute_window_signals(
        source, source_name, target_name, benign_code, canonical, positions, windows,
    )
    labels = read_selected(file, positions, ["Label"])["Label"]
    scored = score_windows(signals, probabilities, labels, positions, windows)
    logger.info("%s -> %s: scored %s windows", source_name, target_name, len(scored))
    return scored, excluded


def correlations(frame: pd.DataFrame, outcome: str, signals: tuple[str, ...]) -> list[dict]:
    """Return descriptive Spearman estimates, skipping degenerate comparisons."""
    results = []
    for signal in signals:
        paired = frame[[signal, outcome]].dropna()
        rho = None
        if len(paired) >= 3 and paired[signal].nunique() > 1 and paired[outcome].nunique() > 1:
            rho = float(spearmanr(paired[signal], paired[outcome]).statistic)
        results.append({"signal": signal, "outcome": outcome, "n": len(paired), "spearman": rho})
    return results


def summarize_pilot(windows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize each direction and pooled windows, with a mixed-label sensitivity check."""
    comparisons, errors = [], []
    grouped = list(windows.groupby(["source", "target"])) + [(("pooled", "pooled"), windows)]
    for (source, target), group in grouped:
        mixed = group[(group.n_attack > 0) & (group.n_benign > 0)]
        for scope, frame in (("all", group), ("mixed", mixed)):
            keys = {"source": source, "target": target, "scope": scope}
            comparisons.extend({**keys, **r} for r in correlations(frame, "macro_f1", SIGNALS))
            estimates = {
                "source_f1_baseline": frame.source_f1_baseline,
                "soft_macro_f1": frame.soft_macro_f1,
                "constant_0_5_posthoc": CONSTANT_F1_REFERENCE,
            }
            for estimator, estimate in estimates.items():
                errors.append({
                    **keys, "estimator": estimator, "n": len(frame),
                    "mae": (frame.macro_f1 - estimate).abs().mean(),
                })
    return pd.DataFrame(comparisons), pd.DataFrame(errors)


def main(argv: list[str] | None = None) -> int:
    """Write a reproducible study run under a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-sample", type=int, default=TRAINING_SAMPLE)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    pa.set_cpu_count(CPU_THREADS)

    # Existing SHAP experiments use an Arrow conversion with a smaller RAM peak.
    from scripts.shap_round2 import lean_parquet_reads

    lean_parquet_reads()
    encoder = LabelEncoder().fit(SHARED_CLASSES)
    sources = {name: fit_source(name, args.training_sample, encoder) for name in ("ids2017", "ids2018")}
    drift, attributions = compute_class_drift(sources, encoder)
    drift.to_csv(args.output / "class_drift.csv", index=False)
    attributions.to_csv(args.output / "class_attributions.csv", index=False)
    class_correlations = []
    for (source, target), group in drift.groupby(["source", "target"]):
        for scope, frame in (("all", group), ("support_at_least_30", group[group.support_at_least_30])):
            class_correlations.extend(
                {"source": source, "target": target, "scope": scope, **record}
                for record in correlations(frame, "transfer_recall",
                                           ("shap_spearman", "shap_top_10_jaccard"))
            )
    pd.DataFrame(class_correlations).to_csv(args.output / "class_correlations.csv", index=False)

    benign_code = int(encoder.transform([BENIGN])[0])
    window_frames, excluded_rows = [], {}
    for source, target in (("ids2017", "ids2018"), ("ids2018", "ids2017")):
        frame, count = compute_pilot(sources[source], source, target, benign_code)
        window_frames.append(frame)
        excluded_rows[target] = count
    windows = pd.concat(window_frames, ignore_index=True)
    windows.to_csv(args.output / "pilot_windows.csv", index=False)
    signal_correlations, errors = summarize_pilot(windows)
    signal_correlations.to_csv(args.output / "pilot_correlations.csv", index=False)
    errors.to_csv(args.output / "pilot_mae.csv", index=False)
    manifest = {
        "random_state": RANDOM_STATE, "model": MODEL,
        "model_params": sources["ids2017"].model.get_params(),
        "training_sample_per_corpus": args.training_sample,
        "input_parquet": {"ids2017": str(IDS2017_PARQUET.relative_to(ROOT)),
                          "ids2018": str(IDS2018_PARQUET.relative_to(ROOT))},
        "windows_per_capture": WINDOW_COUNT, "max_rows_per_window": WINDOW_SAMPLE,
        "rows_excluded_from_pilot_for_capture_dates": excluded_rows,
        "max_shap_rows": SHAP_SAMPLE, "max_distribution_rows": DISTRIBUTION_SAMPLE,
        "top_k": TOP_K, "min_recall_support": MIN_RECALL_SUPPORT,
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "shap", "pyarrow",
        )},
    }
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
