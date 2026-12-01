"""Describe a new dataset in YAML and load it the same way every time.

A spec says where the files are, which column is the label and which columns
must go. Everything the generic trainer needs to know about a dataset lives
in the spec, so adding a dataset means writing a YAML file, not code. See
``dgx/datasets/template.yaml`` for every key with a comment.
"""

from __future__ import annotations

import glob
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dgx.common import PROJECT_ROOT, DgxError

logger = logging.getLogger("dgx.dataset")

_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
_KNOWN_KEYS = {
    "name", "data_dir", "files", "label_col", "label_fillna", "label_aliases",
    "drop_labels", "drop_cols", "categorical_cols", "column_names",
    "strip_column_names", "min_class_rows", "drop_duplicates", "notes",
}


@dataclass
class DatasetSpec:
    name: str
    data_dir: Path
    files: list[str]
    label_col: str
    label_fillna: str | None = None
    label_aliases: dict[str, str] = field(default_factory=dict)
    drop_labels: list[str] = field(default_factory=list)
    drop_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    column_names: list[str] | None = None
    strip_column_names: bool = True
    min_class_rows: int = 10
    drop_duplicates: bool = False
    source: Path | None = None


# ----------------------------------------------------------------------
def load_spec(path: Path, data_dir_override: Path | None = None) -> DatasetSpec:
    """Read and validate a YAML spec. Every mistake is reported by name."""
    import yaml

    if not path.is_file():
        raise DgxError(f"dataset spec not found: {path}")
    try:
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise DgxError(f"{path}: invalid YAML ({exc})") from exc
    if not isinstance(raw, dict):
        raise DgxError(f"{path}: the top level must be a mapping of keys")

    unknown = set(raw) - _KNOWN_KEYS
    if unknown:
        # A typo such as `drop_col:` would otherwise be ignored and the column
        # would silently stay in the features.
        raise DgxError(f"{path}: unknown key(s) {sorted(unknown)}; allowed: {sorted(_KNOWN_KEYS)}")
    for key in ("name", "files", "label_col"):
        if not raw.get(key):
            raise DgxError(f"{path}: required key {key!r} is missing or empty")

    files = raw["files"]
    if isinstance(files, str):
        files = [files]
    for key in ("drop_labels", "drop_cols", "categorical_cols"):
        value = raw.get(key) or []
        if not isinstance(value, list):
            raise DgxError(f"{path}: {key!r} must be a list")
    aliases = raw.get("label_aliases") or {}
    if not isinstance(aliases, dict):
        raise DgxError(f"{path}: 'label_aliases' must be a mapping")

    data_dir = data_dir_override or Path(str(raw.get("data_dir") or "."))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    min_rows = int(raw.get("min_class_rows", 10))
    if min_rows < 2:
        raise DgxError(f"{path}: min_class_rows must be >= 2 (a stratified split needs 2 per class)")

    name = str(raw["name"])
    if not name.replace("_", "").replace("-", "").isalnum():
        raise DgxError(f"{path}: name {name!r} may only use letters, digits, '-' and '_'")

    return DatasetSpec(
        name=name,
        data_dir=data_dir,
        files=[str(f) for f in files],
        label_col=str(raw["label_col"]),
        label_fillna=raw.get("label_fillna"),
        label_aliases={str(k).strip().lower(): str(v) for k, v in aliases.items()},
        drop_labels=[str(x) for x in raw.get("drop_labels") or []],
        drop_cols=[str(x) for x in raw.get("drop_cols") or []],
        categorical_cols=[str(x) for x in raw.get("categorical_cols") or []],
        column_names=raw.get("column_names"),
        strip_column_names=bool(raw.get("strip_column_names", True)),
        min_class_rows=min_rows,
        drop_duplicates=bool(raw.get("drop_duplicates", False)),
        source=path,
    )


def resolve_files(spec: DatasetSpec) -> list[Path]:
    """Expand the globs in deterministic order. Fails if any pattern is empty."""
    if not spec.data_dir.is_dir():
        raise DgxError(f"{spec.name}: data_dir {spec.data_dir} does not exist (use --data-dir)")
    found: list[Path] = []
    for pattern in spec.files:
        matches = sorted(Path(p) for p in glob.glob(str(spec.data_dir / pattern)))
        if not matches:
            raise DgxError(f"{spec.name}: no file matches {pattern!r} in {spec.data_dir}")
        found.extend(m for m in matches if m not in found)
    for f in found:
        if f.suffix.lower() not in {".csv", ".parquet", ".pq"}:
            raise DgxError(f"{spec.name}: {f.name} is neither .csv nor .parquet")
    return found


# ----------------------------------------------------------------------
def _read_csv(path: Path, spec: DatasetSpec, nrows: int | None = None) -> pd.DataFrame:
    kwargs: dict[str, Any] = {"low_memory": False, "nrows": nrows}
    if spec.column_names:
        kwargs.update(header=None, names=spec.column_names)
    last_error: Exception | None = None
    for enc in _ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    raise DgxError(f"{path.name}: could not decode with {_ENCODINGS}: {last_error}")


def _read_one(path: Path, spec: DatasetSpec, nrows: int | None = None) -> pd.DataFrame:
    try:
        if path.suffix.lower() == ".csv":
            df = _read_csv(path, spec, nrows)
        else:
            df = pd.read_parquet(path)
            if nrows is not None:
                df = df.head(nrows)
    except DgxError:
        raise
    except Exception as exc:  # noqa: BLE001 - name the file that broke
        raise DgxError(f"cannot read {path}: {type(exc).__name__}: {exc}") from exc
    if spec.strip_column_names:
        df.columns = [str(c).strip() for c in df.columns]
    return df


def peek_columns(spec: DatasetSpec, path: Path) -> list[str]:
    return list(_read_one(path, spec, nrows=5).columns)


def _shrink(df: pd.DataFrame, keep_text: set[str]) -> pd.DataFrame:
    """float64 -> float32 and int64 -> smallest int, file by file.

    Done per file, before concatenation, so the peak is one file at full
    width rather than the whole dataset.
    """
    for col in df.columns:
        if col in keep_text:
            continue
        s = df[col]
        if pd.api.types.is_float_dtype(s):
            df[col] = s.astype(np.float32)
        elif pd.api.types.is_integer_dtype(s):
            df[col] = pd.to_numeric(s, downcast="integer")
    return df


def clean_labels(y: pd.Series, spec: DatasetSpec) -> pd.Series:
    """Fill, strip and alias the label exactly as the spec says.

    Missing labels are found explicitly (NaN, empty, 'nan', 'None') rather
    than through ``astype(str)``: pandas 2 turns NaN into the text 'nan' but
    pandas 3 keeps it missing, and a missing label must never reach training.
    """
    text = y.astype("object").where(y.notna(), None)
    text = pd.Series(
        [None if v is None else str(v).strip() for v in text], index=y.index, dtype="object"
    )
    missing = text.isna() | text.isin(["", "nan", "NaN", "None"])
    if missing.any():
        if spec.label_fillna is None:
            raise DgxError(
                f"{spec.name}: {int(missing.sum()):,} rows have an empty label. Set "
                "label_fillna in the spec (e.g. 'Normal') if empty means normal traffic."
            )
        text[missing] = str(spec.label_fillna)
    # CIC-IDS2017 ships "Web Attack � XSS" (a broken dash); other exports
    # use en/em dashes. All become a plain '-' so one spelling reaches training.
    text = text.str.replace(r"[–—�]", "-", regex=True)
    if spec.label_aliases:
        mapped = text.str.lower().map(spec.label_aliases)
        text = mapped.where(mapped.notna(), text)
    return text.astype(str)


def load_dataset(spec: DatasetSpec) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load every file, clean the label, drop what the spec says.

    Returns the frame (features + label column) and a dict of what was
    removed, which the trainer writes into metadata.json so the row count in
    the report can always be traced back to the raw files.
    """
    files = resolve_files(spec)
    keep_text = {spec.label_col, *spec.categorical_cols}
    frames: list[pd.DataFrame] = []
    rows_per_file: dict[str, int] = {}

    for path in files:
        df = _read_one(path, spec)
        if spec.label_col not in df.columns:
            raise DgxError(
                f"{path.name}: label column {spec.label_col!r} not found. "
                f"Columns are: {', '.join(map(str, df.columns[:20]))}"
                + (" ..." if len(df.columns) > 20 else "")
            )
        # CIC exports repeat the header row inside the file.
        embedded = df[spec.label_col].astype(str).str.strip() == spec.label_col
        if embedded.any():
            df = df.loc[~embedded]
        rows_per_file[path.name] = len(df)
        frames.append(_shrink(df, keep_text))
        logger.info("  read %-40s %12s rows", path.name, f"{len(df):,}")

    # Files exported with slightly different schemas: keep the common columns.
    common = set(frames[0].columns)
    for df in frames[1:]:
        common &= set(df.columns)
    dropped_schema = sorted(set().union(*(set(f.columns) for f in frames)) - common)
    if dropped_schema:
        logger.warning("Columns missing from some files, dropped: %s", dropped_schema)
    ordered = [c for c in frames[0].columns if c in common]
    data = pd.concat([f[ordered] for f in frames], ignore_index=True)
    del frames

    report: dict[str, Any] = {
        "files": [str(f) for f in files],
        "rows_per_file": rows_per_file,
        "rows_loaded": len(data),
        "columns_not_in_every_file": dropped_schema,
    }

    missing_drop = [c for c in spec.drop_cols if c not in data.columns]
    if missing_drop:
        logger.warning("drop_cols not present (ignored): %s", missing_drop)
    missing_cat = [c for c in spec.categorical_cols if c not in data.columns]
    if missing_cat:
        raise DgxError(f"{spec.name}: categorical_cols not in the data: {missing_cat}")
    if spec.label_col in spec.drop_cols:
        raise DgxError(f"{spec.name}: the label column is listed in drop_cols")
    data = data.drop(columns=[c for c in spec.drop_cols if c in data.columns])
    report["dropped_columns"] = [c for c in spec.drop_cols if c not in missing_drop]

    data[spec.label_col] = clean_labels(data[spec.label_col], spec)

    if spec.drop_labels:
        mask = data[spec.label_col].isin(spec.drop_labels)
        report["rows_dropped_by_label"] = int(mask.sum())
        data = data.loc[~mask]

    if spec.drop_duplicates:
        before = len(data)
        data = data.drop_duplicates()
        report["duplicates_dropped"] = before - len(data)
        logger.info("Dropped %s duplicate rows", f"{before - len(data):,}")

    counts = data[spec.label_col].value_counts()
    rare = counts[counts < spec.min_class_rows]
    if len(rare):
        logger.warning(
            "Dropping %d class(es) with fewer than %d rows: %s",
            len(rare), spec.min_class_rows, rare.to_dict(),
        )
        data = data.loc[~data[spec.label_col].isin(rare.index)]
    report["classes_dropped_too_rare"] = {str(k): int(v) for k, v in rare.items()}

    if data[spec.label_col].nunique() < 2:
        raise DgxError(f"{spec.name}: fewer than 2 classes left after cleaning")

    data = data.reset_index(drop=True)
    report["rows_final"] = len(data)
    report["class_counts"] = {str(k): int(v) for k, v in data[spec.label_col].value_counts().items()}
    return data, report
