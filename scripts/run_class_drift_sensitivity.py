"""Repeat the classwise drift study across model seeds and SHAP top-k values."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_explanation_drift import (  # noqa: E402
    CPU_THREADS,
    MODEL,
    TRAINING_SAMPLE,
    Source,
    compute_class_drift,
    correlations,
    rank_drift,
)
from scripts.shap_round2 import lean_parquet_reads  # noqa: E402
from src.config.constants import RANDOM_STATE  # noqa: E402
from src.crossdataset.labels import SHARED_CLASSES  # noqa: E402
from src.crossdataset.loaders import load_ids2017, load_ids2018  # noqa: E402
from src.crossdataset.splits import chronological_split  # noqa: E402
from src.ids2018.models import build_model  # noqa: E402
from src.ids2018.preprocessing import Ids2018Preprocessor  # noqa: E402

logger = logging.getLogger(__name__)
TOP_K_VALUES = (5, 10, 20)


def summarize_seed(drift: pd.DataFrame, attributions: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Calculate per-direction attribution similarity and recall correlations."""
    profiles = {
        key: profile.set_index("feature").mean_abs_shap.sort_index()
        for key, profile in attributions.groupby(["dataset", "class"])
    }
    frame = drift.copy()
    for k in TOP_K_VALUES:
        overlap = []
        for source, target, name in frame[["source", "target", "class"]].itertuples(index=False):
            left, right = profiles[source, name].align(profiles[target, name], join="outer")
            if left.isna().any() or right.isna().any():
                raise ValueError(f"Mismatched SHAP feature profiles for {name}")
            overlap.append(rank_drift(left.to_numpy(), right.to_numpy(), k, left.index.to_list())[1])
        frame[f"shap_top_{k}_jaccard"] = overlap

    results = []
    signals = ("shap_spearman", *(f"shap_top_{k}_jaccard" for k in TOP_K_VALUES))
    for (source, target), group in frame.groupby(["source", "target"]):
        for scope, selected in (
            ("all", group),
            ("support_at_least_30", group[group.support_at_least_30]),
        ):
            results.extend(
                {"seed": seed, "source": source, "target": target, "scope": scope, **row}
                for row in correlations(selected, "transfer_recall", signals)
            )
    return pd.DataFrame(results)


def main(argv: list[str] | None = None) -> int:
    """Keep data and the SHAP cohort fixed while varying the model seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    pa.set_cpu_count(CPU_THREADS)
    lean_parquet_reads()

    baseline = (
        pd.read_csv(args.base_run / "class_drift.csv", float_precision="round_trip"),
        pd.read_csv(args.base_run / "class_attributions.csv", float_precision="round_trip"),
    )
    summaries = [summarize_seed(*baseline, RANDOM_STATE)]
    summaries[0].to_csv(args.output / "correlations.csv", index=False)

    model_seeds = (RANDOM_STATE + 1, RANDOM_STATE + 2)
    encoder = LabelEncoder().fit(SHARED_CLASSES)
    sources: dict[int, dict[str, Source]] = {seed: {} for seed in model_seeds}
    for name, loader in (("ids2017", load_ids2017), ("ids2018", load_ids2018)):
        corpus = loader(target=TRAINING_SAMPLE, seed=RANDOM_STATE)
        split = chronological_split(corpus.y, corpus.order_key, corpus.group, seed=RANDOM_STATE)
        preprocessor = Ids2018Preprocessor()
        training = preprocessor.fit_transform(corpus.X.iloc[split.train])
        training_labels = encoder.transform(corpus.y.iloc[split.train])
        held_out = corpus.X.iloc[split.test].reset_index(drop=True)
        held_out_labels = encoder.transform(corpus.y.iloc[split.test])
        names = corpus.X.columns.to_list()
        del corpus
        for seed in model_seeds:
            model = build_model(MODEL).set_params(
                random_state=seed, n_jobs=CPU_THREADS, verbosity=-1,
            )
            model.fit(training, training_labels)
            sources[seed][name] = Source(model, preprocessor, held_out, held_out_labels, names)
            logger.info("Fitted %s (model seed %d)", name, seed)
        del training, training_labels

    drift_frames = [baseline[0].assign(seed=RANDOM_STATE)]
    for seed in model_seeds:
        drift, attributions = compute_class_drift(sources.pop(seed), encoder)
        drift_frames.append(drift.assign(seed=seed))
        summaries.append(summarize_seed(drift, attributions, seed))
        attributions.to_csv(args.output / f"attributions_seed_{seed}.csv", index=False)
        logger.info("Scored classwise drift for model seed %d", seed)
    pd.concat(drift_frames, ignore_index=True).to_csv(args.output / "class_drift.csv", index=False)
    pd.concat(summaries, ignore_index=True).to_csv(args.output / "correlations.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
