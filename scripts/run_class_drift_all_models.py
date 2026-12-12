"""Measure classwise SHAP drift for seven classifiers and five model seeds."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import shap
from sklearn.base import BaseEstimator
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_class_drift_sensitivity import summarize_seed  # noqa: E402
from scripts.run_crossdataset import seed_model  # noqa: E402
from scripts.run_explanation_drift import (  # noqa: E402
    CPU_THREADS, TRAINING_SAMPLE, Source, compute_class_drift, sample_positions,
)
from scripts.shap_importance import explain, shap_array  # noqa: E402
from scripts.shap_round2 import lean_parquet_reads  # noqa: E402
from src.config.constants import RANDOM_STATE  # noqa: E402
from src.crossdataset.labels import SHARED_CLASSES  # noqa: E402
from src.crossdataset.loaders import IDS2017_PARQUET, IDS2018_PARQUET, load_ids2017, load_ids2018  # noqa: E402
from src.crossdataset.splits import chronological_split  # noqa: E402
from src.ids2018.models import BUILDERS, build_model, fit_model  # noqa: E402
from src.ids2018.preprocessing import Ids2018Preprocessor  # noqa: E402

logger = logging.getLogger(__name__)
MODELS = ("lightgbm", "logistic_regression", "mlp", "xgboost", "catboost", "random_forest", "stacking")
SEEDS = tuple(range(RANDOM_STATE, RANDOM_STATE + 5))
SHAP_ROWS_PER_CLASS = 32
LINEAR_BACKGROUND = 256
PERMUTATION_BACKGROUND = 2
PERMUTATIONS = 3
EXPLAINER = {
    "lightgbm": "TreeSHAP (raw margin)",
    "xgboost": "TreeSHAP (raw margin)",
    "catboost": "Native TreeSHAP (raw margin)",
    "random_forest": "TreeSHAP (probability)",
    "logistic_regression": "Linear SHAP (raw score)",
    "mlp": "Permutation SHAP (probability)",
    "stacking": "Permutation SHAP (probability)",
}


def prepare_data(cache: Path, encoder: LabelEncoder) -> None:
    """Prepare the fixed development split once per cache and save trusted local objects."""
    cache.mkdir(parents=True, exist_ok=True)
    pa.set_cpu_count(CPU_THREADS)
    lean_parquet_reads()
    for name, load, path in (
        ("ids2017", load_ids2017, IDS2017_PARQUET), ("ids2018", load_ids2018, IDS2018_PARQUET),
    ):
        destination = cache / f"{name}.joblib"
        if destination.exists():
            continue
        corpus = load(target=TRAINING_SAMPLE, seed=RANDOM_STATE)
        part = chronological_split(corpus.y, corpus.order_key, corpus.group, seed=RANDOM_STATE)
        prep = Ids2018Preprocessor()
        payload = {
            "train": prep.fit_transform(corpus.X.iloc[part.train]),
            "y_train": encoder.transform(corpus.y.iloc[part.train]),
            "test": corpus.X.iloc[part.test].reset_index(drop=True),
            "y_test": encoder.transform(corpus.y.iloc[part.test]),
            "preprocessor": prep, "features": corpus.X.columns.to_list(),
            "training_sample": TRAINING_SAMPLE, "seed": RANDOM_STATE,
            "input_mtime_ns": path.stat().st_mtime_ns,
        }
        temporary = destination.with_suffix(".tmp")
        joblib.dump(payload, temporary)
        os.replace(temporary, destination)
        logger.info("Saved the fixed split for %s", name)
        del payload, corpus


def build_seeded(name: str, seed: int, threads: int, accelerator: str = "cpu") -> BaseEstimator:
    """Keep builder settings and bound threads throughout nested estimators."""
    model = seed_model(build_model(name, accelerator=accelerator), seed)
    threads_by_param = {
        key: threads for key in model.get_params(deep=True) if key.split("__")[-1] == "n_jobs"
    }
    if name == "stacking":
        threads_by_param["n_jobs"] = 1
    if name == "catboost":
        threads_by_param["thread_count"] = threads
    return model.set_params(**threads_by_param)


def explain_model(
    model: BaseEstimator, name: str, background: np.ndarray, rows: np.ndarray,
) -> np.ndarray:
    """Choose an explainer for the complete fitted classifier."""
    if name == "catboost":
        from catboost import Pool

        native = model.get_feature_importance(Pool(rows), type="ShapValues")
        values = np.transpose(native[:, :, :-1], (0, 2, 1))
    elif name in {"mlp", "stacking"}:
        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.PermutationExplainer(model.predict_proba, masker, seed=RANDOM_STATE)
        max_evals = PERMUTATIONS * (2 * rows.shape[1] + 1)
        # Permutation SHAP repeatedly scores small batches. Serial prediction
        # avoids starting thread pools for each batch of masked rows.
        estimators = model.estimators_ if name == "stacking" else []
        previous = [estimator.get_params()["n_jobs"] for estimator in estimators]
        try:
            for estimator in estimators:
                estimator.set_params(n_jobs=1)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
                    category=UserWarning,
                )
                values = explainer(rows, max_evals=max_evals, silent=True).values
        finally:
            for estimator, threads in zip(estimators, previous, strict=True):
                estimator.set_params(n_jobs=threads)
    else:
        values = explain(model, name, background, rows)
    normalized = shap_array(values, *rows.shape)
    if normalized.shape[-1] != len(model.classes_) or not np.isfinite(normalized).all():
        raise ValueError(f"Invalid per-class SHAP values for {name}")
    return normalized


def forest_chunk(path: Path, rows: np.ndarray) -> np.ndarray:
    """Run exact tree attribution on an independent row block."""
    model = joblib.load(path)
    return explain_model(model, "random_forest", rows[:1], rows)


def explain_forest(
    model: BaseEstimator, name: str, background: np.ndarray, rows: np.ndarray, *,
    checkpoints: dict[int, Path], threads: int,
) -> np.ndarray:
    """Run Random Forest's exact, single-threaded TreeSHAP across Python processes."""
    path = checkpoints[id(model)]
    chunks = np.array_split(rows, min(threads, len(rows)))
    return np.concatenate(joblib.Parallel(n_jobs=len(chunks))(
        joblib.delayed(forest_chunk)(path, chunk) for chunk in chunks
    ))


def summarize(output: Path) -> None:
    """Rebuild reviewable CSVs from finished model-seed pairs only."""
    completed = sorted((output / "checkpoints").glob("*/*.done"))
    if not completed:
        return
    for filename in ("class_drift.csv", "correlations.csv", "attributions.csv"):
        frames = [pd.read_csv(marker.parent / filename, float_precision="round_trip")
                  for marker in completed]
        data = pd.concat(frames, ignore_index=True)
        temporary = output / f"{filename}.tmp"
        data.to_csv(temporary, index=False)
        os.replace(temporary, output / filename)


def main(argv: list[str] | None = None) -> int:
    """Fit and checkpoint a full or explicitly selected model-seed matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=tuple(BUILDERS), default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--threads", type=int, default=CPU_THREADS)
    parser.add_argument("--catboost-accelerator", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    encoder = LabelEncoder().fit(SHARED_CLASSES)
    prepare_data(args.cache, encoder)
    data = {name: joblib.load(args.cache / f"{name}.joblib", mmap_mode="r")
            for name in ("ids2017", "ids2018")}
    for name, path in (("ids2017", IDS2017_PARQUET), ("ids2018", IDS2018_PARQUET)):
        info = data[name]
        if (info["seed"], info["training_sample"], info.get("input_mtime_ns")) != (
            RANDOM_STATE, TRAINING_SAMPLE, path.stat().st_mtime_ns,
        ):
            raise ValueError(f"Rebuild the stale preparation cache for {name}")

    provenance = {
        "models": list(MODELS), "model_seeds": list(SEEDS), "cohort_seed": RANDOM_STATE,
        "rows_per_corpus": TRAINING_SAMPLE, "shap_rows_per_class": SHAP_ROWS_PER_CLASS,
        "linear_background": LINEAR_BACKGROUND, "permutation_background": PERMUTATION_BACKGROUND,
        "permutations": PERMUTATIONS, "threads": args.threads,
        "input_mtime_ns": {name: info["input_mtime_ns"] for name, info in data.items()},
        "explainers": EXPLAINER,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != provenance:
        raise ValueError("Output directory already contains a different experiment protocol")
    manifest.write_text(json.dumps(provenance, indent=2) + "\n")

    for model_name in args.models:
        for seed in args.seeds:
            checkpoint = args.output / "checkpoints" / f"{model_name}_{seed}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            accelerator = args.catboost_accelerator if model_name == "catboost" else "cpu"
            placement = checkpoint / "accelerator.txt"
            if placement.exists() and placement.read_text().strip() != accelerator:
                raise ValueError(f"Existing fit for {model_name} seed {seed} uses a different accelerator")
            if not placement.exists() and accelerator != "cpu" and list(checkpoint.glob("*.joblib")):
                raise ValueError(f"Existing CPU fit for {model_name} seed {seed}")
            placement.write_text(accelerator + "\n")
            if (checkpoint / "completed.done").exists():
                continue
            sources, backgrounds, model_paths = {}, {}, {}
            for dataset, info in data.items():
                artifact = checkpoint / f"{dataset}.joblib"
                if artifact.exists():
                    model = joblib.load(artifact)
                else:
                    logger.info("Fitting %s seed %d on %s", model_name, seed, dataset)
                    model = build_seeded(model_name, seed, args.threads, accelerator)
                    fit_model(model_name, model, info["train"], info["y_train"])
                    temporary = artifact.with_suffix(".tmp")
                    joblib.dump(model, temporary)
                    os.replace(temporary, artifact)
                model_paths[id(model)] = artifact
                sources[dataset] = Source(model, info["preprocessor"], info["test"],
                                          info["y_test"], info["features"])
                background_n = LINEAR_BACKGROUND if model_name == "logistic_regression" else PERMUTATION_BACKGROUND
                backgrounds[dataset] = info["train"][sample_positions(len(info["train"]), background_n)]
            is_forest = model_name == "random_forest"
            explainer = (partial(explain_forest, checkpoints=model_paths, threads=args.threads)
                         if is_forest else explain_model)
            drift, attributions = compute_class_drift(
                sources, encoder, model_name=model_name, shap_sample=SHAP_ROWS_PER_CLASS,
                explain_rows=explainer, backgrounds=backgrounds, batch_shap=is_forest,
            )
            checks = summarize_seed(drift, attributions, seed)
            record = {"model": model_name, "seed": seed, "explainer": EXPLAINER[model_name]}
            drift.assign(**record).to_csv(checkpoint / "class_drift.csv", index=False)
            attributions.assign(**record).to_csv(checkpoint / "attributions.csv", index=False)
            checks.assign(**record).to_csv(checkpoint / "correlations.csv", index=False)
            (checkpoint / "completed.done").touch()
            summarize(args.output)
            logger.info("Finished %s seed %d", model_name, seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
