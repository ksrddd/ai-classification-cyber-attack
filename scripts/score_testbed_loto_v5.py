"""Score cross-dataset flow windows with LightGBM before joining target truth."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from scripts.prepare_testbed_loto_v5 import CACHE, legacy_cache
from scripts.run_explanation_drift import Source, predict_probabilities
from scripts.run_f1_estimator_comparison import EPSILON, logit_feature
from scripts.run_testbed_loto_v4 import BASELINE, CFG, CIC, DATASETS, PAIRS, expected, rates
from src.config.constants import RANDOM_STATE
from src.crossdataset.labels import SHARED_CLASSES
from src.ids2018.models import build_model
from src.ids2018.preprocessing import Ids2018Preprocessor

LOGGER = logging.getLogger(__name__)


def attack(dataset: str, labels: pd.Series) -> np.ndarray:
    """Apply the frozen v4 binary interpretation after shared label mapping."""
    return labels.ne("Benign").to_numpy() if dataset in CIC[:2] else labels.eq(1).to_numpy()


def fit_source(dataset: str) -> None:
    """Fit the v4 recipe using only the strict classifier-fit partition."""
    x, rows, _ = joblib.load(CACHE / f"{dataset}.strict.joblib", mmap_mode="r")
    train = rows.partition.eq("classifier_fit")
    cal = rows.partition.eq("source_validation")
    y, y_ref = rows.loc[train, "train_label"], rows.loc[cal, "train_label"]
    train_classes = np.unique(attack(dataset, y))
    pd.DataFrame([dict(dataset=dataset, n_fit=len(y), n_calibration=len(y_ref),
                       fit_attack=int(attack(dataset, y).sum()),
                       cal_attack=int(attack(dataset, y_ref).sum()), model_available=len(train_classes) == 2,
                       calibration_available=len(np.unique(attack(dataset, y_ref))) == 2)]).to_csv(
        CACHE / f"{dataset}.strict_model_status.csv", index=False)
    path = CACHE / f"{dataset}.strict_model.joblib"
    if len(train_classes) < 2:
        path.unlink(missing_ok=True)
        return
    if dataset == "ids2018":
        encoder = LabelEncoder().fit(SHARED_CLASSES)
        assert encoder.classes_[0] == "Benign"
        y = encoder.transform(y)
        y_ref = encoder.transform(y_ref)
    else:
        y, y_ref = y.to_numpy(), y_ref.to_numpy()
    prep = Ids2018Preprocessor()
    model = build_model(CFG["classifier"]).set_params(n_jobs=CFG["threads_per_worker"], verbosity=-1)
    assert model.random_state == RANDOM_STATE
    model.fit(prep.fit_transform(x.loc[train]), y)
    assert model.classes_[0] == 0
    joblib.dump(Source(model, prep, x.loc[cal], y_ref, list(x)), path)
    pd.DataFrame({"dataset": dataset, "candidate_feature": list(x),
                  "fitted_feature": [f in prep.feature_names for f in x]}).to_csv(
        CACHE / f"{dataset}.strict_features.csv", index=False)


@dataclass
class Signals:
    """Unlabeled target-window signals conditioned on source validation alone."""

    source: Source
    baseline: dict
    calibrator: LogisticRegression | None

    @classmethod
    def from_source(cls, source: Source) -> Signals:
        """Compute source-validation rates and fit sigmoid on source validation only."""
        reference = cls.probabilities(source, source.x)
        labels = source.y != 0
        decisions = reference >= CFG["hard_attack_threshold"]
        baseline = expected(labels, decisions)
        model = None
        if len(np.unique(labels)) == 2:
            model = LogisticRegression(random_state=RANDOM_STATE).fit(logit_feature(reference), labels)
        return cls(source, baseline, model)

    @staticmethod
    def probabilities(source: Source, frame: pd.DataFrame) -> np.ndarray:
        """Score raw attack probabilities with fixed, source-fitted preprocessing."""
        assert list(frame) == source.feature_names
        if frame.empty:
            return np.empty(0)
        return 1 - predict_probabilities(source, source.preprocessor.transform(frame))[:, 0]

    def predict(self, target: pd.DataFrame, windows: dict) -> tuple[pd.DataFrame, np.ndarray]:
        """Predict from window members and features without a target-label argument."""
        raw = self.probabilities(self.source, target)
        decision = raw >= CFG["hard_attack_threshold"]
        calibrated = self.calibrator.predict_proba(logit_feature(raw))[:, 1] if self.calibrator else None
        tpr, fpr = self.baseline["attack_recall"], self.baseline["fpr"]
        separated = abs(tpr - fpr) > EPSILON
        records = []
        for (partition, window_id), members in windows.items():
            hard = decision[members]
            attack_rate = hard.mean()
            preclip = (attack_rate - fpr) / (tpr - fpr) if separated else np.nan
            prevalence = np.clip(preclip, 0, 1)
            bbse = (rates(prevalence * tpr, (1 - prevalence) * fpr, prevalence * (1 - tpr),
                          (1 - prevalence) * (1 - fpr)) if separated else rates(0, 0, 0, 0))
            sigmoid = expected(calibrated[members], hard) if calibrated is not None else rates(0, 0, 0, 0)
            direct = {"raw": expected(raw[members], hard), "sigmoid": sigmoid,
                      "bbse": bbse, BASELINE: self.baseline}
            records.append(dict(partition=partition, window_id=window_id, n_flows=len(members),
                                pred_attack_rate=attack_rate, bbse_pre_clip=preclip,
                                bbse_prevalence=prevalence, bbse_separation_available=separated,
                                **{f"{method}_{metric}": value for method, counts in direct.items()
                                   for metric, value in counts.items()}))
        return pd.DataFrame(records), decision


def outcomes(labels: np.ndarray, hard: np.ndarray, windows: dict) -> pd.DataFrame:
    """Attach target truth after the blind signals have been committed to disk."""
    rows = []
    for (partition, window_id), members in windows.items():
        pos, pred = labels[members], hard[members]
        tp, fp, fn, tn = (int(bits.sum()) for bits in (pos & pred, ~pos & pred, pos & ~pred, ~pos & ~pred))
        assert tp + fp + fn + tn == len(members)
        rows.append(dict(partition=partition, window_id=window_id, tp=tp, fp=fp, fn=fn, tn=tn,
                         **{f"true_{key}": value for key, value in rates(tp, fp, fn, tn).items()}))
    return pd.DataFrame(rows)


def score(protocol: str, source: str, target: str, scorer: Signals) -> None:
    """Write blind signals and then confusion counts for one direction."""
    old = protocol == "v4_full"
    if old:
        x, y, all_windows, mapping, panel = joblib.load(CACHE / f"{target}.v4_eval.joblib", mmap_mode="r")
        windows = {("evaluation", key): members for key, members in all_windows.items()}
    else:
        x, meta, by_role = joblib.load(CACHE / f"{target}.strict.joblib", mmap_mode="r")
        windows = {(role, key): members for role, items in by_role.items() for key, members in items.items()}
        panel = "chronological"
    if not windows:
        return
    used = np.unique(np.concatenate(list(windows.values())))
    compact = {key: np.searchsorted(used, members) for key, members in windows.items()}
    prefix = CACHE / f"{protocol}.{source}__{target}"
    blind, hard = scorer.predict(x.iloc[used], compact)
    blind = blind.assign(source=source, target=target, panel=panel)
    if old:
        blind["v4_window_id"] = blind.window_id.map({new: old_key for old_key, new in mapping.items()})
    blind.to_csv(f"{prefix}.blind.csv", index=False)
    labels = y if old else meta.train_label
    outcomes(attack(target, labels.iloc[used]), hard, compact).assign(
        source=source, target=target, panel=panel).to_csv(f"{prefix}.truth.csv", index=False)


def score_from(dataset: str) -> None:
    """Reuse one source model and calibration across compatible target corpora."""
    scorer = Signals.from_source(joblib.load(legacy_cache(dataset) / f"{dataset}.model.joblib", mmap_mode="r"))
    for source, target in PAIRS:
        if source == dataset:
            score("v4_full", source, target, scorer)
    model_path = CACHE / f"{dataset}.strict_model.joblib"
    if dataset == "ids2017" or not model_path.exists():
        return
    strict = Signals.from_source(joblib.load(model_path, mmap_mode="r"))
    for source, target in PAIRS:
        if source == dataset and target != "ids2017":
            score("strict_temporal", source, target, strict)


def main() -> None:
    """Fit one strict model or score all directions from one source."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.stage == "fit" and args.dataset != "ids2017":
        fit_source(args.dataset)
    if args.stage == "score":
        score_from(args.dataset)
    LOGGER.info("%s complete for %s", args.stage, args.dataset)


if __name__ == "__main__":
    main()
