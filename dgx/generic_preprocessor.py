"""Feature preparation for any tabular flow dataset.

Wraps the IDS2018 preprocessor (numeric coercion, inf -> NaN, drop constant
columns, median fill, float32, scaling: all fitted on train only) and adds
the one thing it lacks: text columns such as UNSW-NB15's ``proto``,
``service`` and ``state``. Those are ordinal-encoded with a mapping learned on
the training split; a category that appears only in test becomes -1.

Kept in its own module so a pickled preprocessor can be loaded again by
anything that can ``import dgx.generic_preprocessor``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.ids2018.preprocessing import Ids2018Preprocessor

logger = logging.getLogger("dgx.preprocess")

UNSEEN = -1


@dataclass
class GenericPreprocessor:
    categorical_cols: list[str] = field(default_factory=list)
    scaler_kind: str = "standard"
    category_maps: dict[str, dict[str, int]] = field(default_factory=dict)
    numeric: Ids2018Preprocessor | None = None
    ignored_text_cols: list[str] = field(default_factory=list)

    @property
    def feature_names(self) -> list[str]:
        return [] if self.numeric is None else self.numeric.feature_names

    @property
    def dropped_columns(self) -> list[str]:
        base = [] if self.numeric is None else self.numeric.dropped_columns
        return sorted(set(base) | set(self.ignored_text_cols))

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col, mapping in self.category_maps.items():
            values = out[col].astype(str).str.strip().str.lower()
            out[col] = values.map(mapping).fillna(UNSEEN).astype(np.int32)
        return out.drop(columns=[c for c in self.ignored_text_cols if c in out.columns])

    def fit(self, X: pd.DataFrame) -> GenericPreprocessor:
        for col in self.categorical_cols:
            values = X[col].astype(str).str.strip().str.lower()
            cats = sorted(values.unique())
            self.category_maps[col] = {c: i for i, c in enumerate(cats)}
            logger.info("Categorical %-12s -> %d categories", col, len(cats))

        # Text columns that were not declared categorical would be coerced to
        # all-NaN and dropped deep inside the numeric step without a word.
        # Say so here, by name, so a forgotten `categorical_cols` entry shows.
        text_like = [
            c for c in X.columns
            if c not in self.categorical_cols
            and (X[c].dtype == object or pd.api.types.is_string_dtype(X[c]))
        ]
        if text_like:
            numeric_share = {
                c: float(pd.to_numeric(X[c].head(10_000), errors="coerce").notna().mean())
                for c in text_like
            }
            self.ignored_text_cols = [c for c, share in numeric_share.items() if share < 0.5]
            if self.ignored_text_cols:
                logger.warning(
                    "Text columns not listed in categorical_cols are DROPPED: %s. "
                    "Add them to categorical_cols or drop_cols in the spec to silence this.",
                    self.ignored_text_cols,
                )

        self.numeric = Ids2018Preprocessor(scaler_kind=self.scaler_kind)
        self.numeric.fit(self._encode(X))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.numeric is None:
            raise RuntimeError("GenericPreprocessor.transform() called before fit()")
        return self.numeric.transform(self._encode(X))

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)
