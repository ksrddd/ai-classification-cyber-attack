"""Describe a new dataset in YAML and load it the same way every time.

A spec says where the files are, which column is the label and which columns
must go. Everything the generic trainer needs to know about a dataset lives
in the spec, so adding a dataset means writing a YAML file, not code. See
``dgx/datasets/template.yaml`` for every key with a comment.
"""

from __future__ import annotations

import glob
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dgx.common import PROJECT_ROOT, DgxError

logger = logging.getLogger("dgx.dataset")

# utf-8-sig first: it reads plain UTF-8 too, and strips the byte-order mark
# that UNSW-NB15 and ToN_IoT put before their first column name. Read as plain
# utf-8, that column would be called "\ufeffid" and escape drop_cols.
_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
# Files that sit next to the data but are not data.
_IGNORED_NAMES = re.compile(r"^(\.~lock\..*#|desktop\.ini)$", re.IGNORECASE)
# Where the extracted datasets live; specs refer to it as ${IDS_DATA}.
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "external"
_KNOWN_KEYS = {
    "name", "data_dir", "files", "label_col", "label_fillna", "label_aliases",
    "drop_labels", "drop_cols", "categorical_cols", "column_names",
    "strip_column_names", "min_class_rows", "drop_duplicates", "notes", "label_rules",
}


@dataclass
class DatasetSpec:
    name: str
    data_dir: Path
    files: list[str]
    label_col: str
    label_fillna: str | None = None
    label_aliases: dict[str, str] = field(default_factory=dict)
    label_rules: list[tuple[re.Pattern[str], str]] = field(default_factory=list)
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

    rules: list[tuple[re.Pattern[str], str]] = []
    for i, rule in enumerate(raw.get("label_rules") or []):
        if not isinstance(rule, dict) or set(rule) != {"match", "to"}:
            raise DgxError(f"{path}: label_rules[{i}] must have exactly the keys 'match' and 'to'")
        try:
            rules.append((re.compile(str(rule["match"]), re.IGNORECASE), str(rule["to"])))
        except re.error as exc:
            raise DgxError(f"{path}: label_rules[{i}] is not a valid regex ({exc})") from exc

    if data_dir_override is not None:
        data_dir = data_dir_override
    else:
        data_dir = Path(expand_data_dir(str(raw.get("data_dir") or "."), path))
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
        label_rules=rules,
        drop_labels=[str(x) for x in raw.get("drop_labels") or []],
        drop_cols=[str(x) for x in raw.get("drop_cols") or []],
        categorical_cols=[str(x) for x in raw.get("categorical_cols") or []],
        column_names=raw.get("column_names"),
        strip_column_names=bool(raw.get("strip_column_names", True)),
        min_class_rows=min_rows,
        drop_duplicates=bool(raw.get("drop_duplicates", False)),
        source=path,
    )


def expand_data_dir(text: str, spec_path: Path | None = None) -> str:
    """Expand ${IDS_DATA} (default data/external) and any other ${VAR}."""
    env = dict(os.environ)
    env.setdefault("IDS_DATA", str(DEFAULT_DATA_ROOT))
    expanded = re.sub(r"\$\{(\w+)\}", lambda m: env.get(m.group(1), m.group(0)), text)
    left = re.findall(r"\$\{(\w+)\}", expanded)
    if left:
        raise DgxError(f"{spec_path}: environment variable(s) {left} in data_dir are not set")
    return expanded


def resolve_files(spec: DatasetSpec) -> list[Path]:
    """Expand the globs in deterministic order. Fails if any pattern is empty.

    ``**`` matches any depth, so a spec can name a file without knowing the
    folder a zip happened to put it in.
    """
    if not spec.data_dir.is_dir():
        raise DgxError(
            f"{spec.name}: data_dir {spec.data_dir} does not exist. Extract the data "
            "(python -m dgx.extract_datasets), set IDS_DATA, or pass --data-dir"
        )
    found: list[Path] = []
    for pattern in spec.files:
        matches = sorted(
            Path(p) for p in glob.glob(str(spec.data_dir / pattern), recursive=True)
            if Path(p).is_file() and not _IGNORED_NAMES.match(Path(p).name)
        )
        if not matches:
            raise DgxError(f"{spec.name}: no file matches {pattern!r} in {spec.data_dir}")
        found.extend(m for m in matches if m not in found)
    for f in found:
        if f.suffix.lower() not in {".csv", ".parquet", ".pq"}:
            raise DgxError(f"{spec.name}: {f.name} is neither .csv nor .parquet")
    return found


# ----------------------------------------------------------------------
def _norm_col(name: object, strip: bool) -> str:
    text = str(name).replace("\ufeff", "")
    return text.strip() if strip else text


def _read_csv(
    path: Path, spec: DatasetSpec, nrows: int | None = None, skip: set[str] | None = None
) -> pd.DataFrame:
    kwargs: dict[str, Any] = {"low_memory": False, "nrows": nrows}
    if spec.column_names:
        kwargs.update(header=None, names=spec.column_names)
    if skip:
        # Columns in drop_cols are never loaded. On CIC-DDoS2019 and the
        # improved IDS2018 that is several GB of text (IPs, flow IDs,
        # timestamps) that would only be read to be thrown away.
        kwargs["usecols"] = lambda c: _norm_col(c, spec.strip_column_names) not in skip
    last_error: Exception | None = None
    for enc in _ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    raise DgxError(f"{path.name}: could not decode with {_ENCODINGS}: {last_error}")


def _read_one(
    path: Path, spec: DatasetSpec, nrows: int | None = None, skip: set[str] | None = None
) -> pd.DataFrame:
    try:
        if path.suffix.lower() == ".csv":
            df = _read_csv(path, spec, nrows, skip)
        else:
            df = pd.read_parquet(path)
            if nrows is not None:
                df = df.head(nrows)
    except DgxError:
        raise
    except Exception as exc:  # noqa: BLE001 - name the file that broke
        raise DgxError(f"cannot read {path}: {type(exc).__name__}: {exc}") from exc
    df.columns = [_norm_col(c, spec.strip_column_names) for c in df.columns]
    if skip:
        df = df.drop(columns=[c for c in df.columns if c in skip])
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


def numeric_share(values: pd.Series) -> float:
    """Share of *informative* entries that parse as numbers.

    Blanks and '-' are how these exports write "not applicable" (UNSW-NB15's
    ct_ftp_cmd is mostly ' '), so they are left out of the vote.
    """
    text = values.astype("string").str.strip()
    informative = text[text.notna() & ~text.isin(["", "-"])]
    if informative.empty:
        return 1.0
    return float(pd.to_numeric(informative.astype(object), errors="coerce").notna().mean())


def _settle_text_columns(data: pd.DataFrame, keep_text: set[str]) -> list[str]:
    """Give every remaining text column one definite type, in place.

    pandas reads a column holding numbers *and* blanks as object with a mix
    of int and str. Left like that, Parquet refuses to cache it, and the same
    column means different things before and after a cache round trip. A
    mostly-numeric column becomes float32 (blanks -> NaN, filled later with
    the training median); real text becomes the string dtype, for the
    preprocessor to encode or drop by name. Returns the columns made numeric.
    """
    coerced: list[str] = []
    for col in data.columns:
        if col in keep_text:
            continue
        s = data[col]
        if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
            continue
        sample = s.sample(n=min(len(s), 200_000), random_state=0) if len(s) else s
        if numeric_share(sample) >= 0.5:
            text = s.astype("string").str.strip().astype(object)
            data[col] = pd.to_numeric(text, errors="coerce").astype(np.float32)
            coerced.append(col)
        else:
            data[col] = s.astype("string")
    if coerced:
        logger.info("Mixed number/blank columns read as numbers: %s", coerced)
    return coerced


def clean_labels(y: pd.Series, spec: DatasetSpec) -> tuple[pd.Series, dict[str, int]]:
    """Fill, strip, normalise dashes, apply rules, then aliases.

    Returns the labels and how many rows each label rule rewrote, so the
    report can state exactly how many "- Attempted" flows became Benign.

    Missing labels are detected on a nullable string dtype rather than
    through ``astype(str)``: pandas 2 turns NaN into the text 'nan' while
    pandas 3 keeps it missing, and a missing label must never reach training.
    """
    text = y.astype("string").str.strip()
    missing = text.isna() | text.isin(["", "nan", "NaN", "None"])
    if missing.any():
        if spec.label_fillna is None:
            raise DgxError(
                f"{spec.name}: {int(missing.sum()):,} rows have an empty label. Set "
                "label_fillna in the spec (e.g. 'Normal') if empty means normal traffic."
            )
        text = text.mask(missing, str(spec.label_fillna))
    # CIC-IDS2017 ships "Web Attack \ufffd XSS" (a broken dash); other exports
    # use en/em dashes. All become a plain '-' so one spelling reaches training.
    text = text.str.replace("[\u2013\u2014\ufffd]", "-", regex=True)

    # Rules work on the distinct labels (a few dozen), not on every row.
    rule_counts: dict[str, int] = {}
    if spec.label_rules:
        counts = text.value_counts()
        mapping: dict[str, str] = {}
        for label in counts.index:
            for pattern, target in spec.label_rules:
                if pattern.fullmatch(str(label)):
                    mapping[str(label)] = target
                    rule_counts[f"{label} -> {target}"] = int(counts[label])
                    break
        if mapping:
            text = text.replace(mapping)
            for change, n in rule_counts.items():
                logger.info("label rule: %-50s %12s rows", change, f"{n:,}")

    if spec.label_aliases:
        mapped = text.str.lower().map(spec.label_aliases)
        text = mapped.where(mapped.notna(), text)
    return text.astype(str), rule_counts


def load_dataset(spec: DatasetSpec) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load every file, clean the label, drop what the spec says.

    Returns the frame (features + label column) and a dict of what was
    removed, which the trainer writes into metadata.json so the row count in
    the report can always be traced back to the raw files.
    """
    files = resolve_files(spec)
    keep_text = {spec.label_col, *spec.categorical_cols}
    if spec.label_col in spec.drop_cols:
        raise DgxError(f"{spec.name}: the label column is listed in drop_cols")
    overlap = sorted(set(spec.categorical_cols) & set(spec.drop_cols))
    if overlap:
        raise DgxError(f"{spec.name}: {overlap} listed in both categorical_cols and drop_cols")
    skip = set(spec.drop_cols)
    seen_drop: set[str] = set()
    frames: list[pd.DataFrame] = []
    rows_per_file: dict[str, int] = {}

    for path in files:
        header = peek_columns(spec, path)
        seen_drop |= skip & set(header)
        df = _read_one(path, spec, skip=skip)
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
        rows_per_file[str(path.relative_to(spec.data_dir))] = len(df)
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

    missing_drop = [c for c in spec.drop_cols if c not in seen_drop]
    if missing_drop:
        logger.warning("drop_cols not present in any file (ignored): %s", missing_drop)
    missing_cat = [c for c in spec.categorical_cols if c not in data.columns]
    if missing_cat:
        raise DgxError(f"{spec.name}: categorical_cols not in the data: {missing_cat}")
    report["dropped_columns"] = sorted(seen_drop)

    data[spec.label_col], report["label_rule_changes"] = clean_labels(data[spec.label_col], spec)
    report["coerced_to_numeric"] = _settle_text_columns(data, keep_text)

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
