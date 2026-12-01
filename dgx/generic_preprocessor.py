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

from dgx.datasets_spec import numeric_share
from src.ids2018.preprocessing import Ids2018Preprocessor

logger = logging.getLogger("dgx.preprocess")

UNSEEN = -1
MISSING = "<missing>"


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

    @staticmethod
    def _category_text(values: pd.Series) -> pd.Series:
        """One spelling per category, with missing values as their own category.

        A nullable string dtype keeps NaN distinct from text on every pandas
        version; ``astype(str)`` does not (pandas 3 leaves NaN as NaN, and
        sorting a mix of NaN and strings then raises).
        """
        return values.astype("string").str.strip().str.lower().fillna(MISSING)

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col, mapping in self.category_maps.items():
            values = self._category_text(out[col])
            out[col] = values.map(mapping).fillna(UNSEEN).astype(np.int32)
        return out.drop(columns=[c for c in self.ignored_text_cols if c in out.columns])

    def fit(self, X: pd.DataFrame) -> GenericPreprocessor:
        self.category_maps = {}
        for col in self.categorical_cols:
            values = self._category_text(X[col])
            cats = sorted(str(v) for v in values.unique())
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
        self.ignored_text_cols = []
        if text_like:
            # Decide on a seeded random sample, not the first rows: CIC files are
            # ordered by time, so the head can be one attack's traffic only.
            sample_idx = (
                X.sample(n=min(len(X), 200_000), random_state=0).index if len(X) else X.index
            )
            share = {c: numeric_share(X.loc[sample_idx, c]) for c in text_like}
            self.ignored_text_cols = [c for c, v in share.items() if v < 0.5]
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
