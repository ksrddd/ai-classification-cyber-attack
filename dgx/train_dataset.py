"""Train the same 7 models on any dataset described by a YAML spec.

Run::

    python -m dgx.train_dataset --spec dgx/datasets/unsw_nb15.yaml \
        --data-dir /data/UNSW-NB15 --accelerator gpu --resume

Same protocol as the IDS2018 runs: stratified 70/30 split, every statistic
fitted on train only, the seven models from ``src.ids2018.models`` with the
same hyper-parameters, the same metrics and the same output layout. The
training loop itself is ``src.ids2018.train_ids2018.run_training``, reused
as-is, so a model that fails is logged and the others still finish.

Exit codes: 0 all models done, 3 some models failed, 1 every model failed,
2 a setup problem (bad spec, missing file, GPU check) caught before training.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

from dgx.common import (
    DGX_MODELS,
    DGX_RESULTS,
    PROJECT_ROOT,
    DgxError,
    file_lock,
    install_sigterm_handler,
    run_status,
    setup_logging,
    verify_gpu_or_raise,
    write_json,
)
from dgx.datasets_spec import DatasetSpec, load_dataset, load_spec, resolve_files

logger = logging.getLogger("dgx.train")

CACHE_DIR = PROJECT_ROOT / "data" / "dgx"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from src.ids2018.config import MODEL_NAMES, RANDOM_STATE, TEST_SIZE
    from src.ids2018.tuning import DEFAULT_TUNE_SUBSAMPLE

    p = argparse.ArgumentParser(
        prog="dgx.train_dataset",
        description="7-model benchmark on a dataset described by a YAML spec",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--spec", type=Path, required=True, help="dataset YAML (dgx/datasets/*.yaml)")
    p.add_argument("--data-dir", type=Path, default=None, help="overrides data_dir in the spec")
    p.add_argument("--max-rows", type=int, default=None,
                   help="stratified subsample before the split (quick test runs)")
    p.add_argument("--test-size", type=float, default=TEST_SIZE)
    p.add_argument("--seed", type=int, default=RANDOM_STATE)
    p.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES, metavar="NAME")
    p.add_argument("--scaler", choices=["standard", "robust"], default="standard")
    p.add_argument("--class-weighting", choices=["none", "balanced"], default="none")
    p.add_argument("--accelerator", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--gpu-devices", default="0",
                   help="device id *inside* the process; run_all.sh sets CUDA_VISIBLE_DEVICES")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--tune-iter", type=int, default=20)
    p.add_argument("--tune-folds", type=int, default=3)
    p.add_argument("--tune-rows", type=int, default=DEFAULT_TUNE_SUBSAMPLE)
    p.add_argument("--resume", action="store_true", help="skip models already trained")
    p.add_argument("--rebuild-cache", action="store_true", help="re-read the raw files")
    p.add_argument("--dry-run", action="store_true", help="load + split + preprocess, no training")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--models-dir", type=Path, default=None)
    args = p.parse_args(argv)

    if not 0.05 <= args.test_size <= 0.5:
        p.error("--test-size must be between 0.05 and 0.5")
    if args.max_rows is not None and args.max_rows < 1000:
        p.error("--max-rows must be at least 1000")
    return args


def _run_tag(spec: DatasetSpec, args: argparse.Namespace) -> str:
    # No suffix for all rows: "unsw_nb15" + "_full" would read as the separate
    # unsw_nb15_full spec (the raw files). A subsample is tagged by its size.
    tag = spec.name
    if args.max_rows:
        tag += f"_{args.max_rows // 1000}k" if args.max_rows % 1000 == 0 else f"_{args.max_rows}"
    if args.tune:
        tag += "_tuned"
    if args.seed != 42:
        tag += f"_seed{args.seed}"
    return tag


# ----------------------------------------------------------------------
# Cleaned-data cache
# ----------------------------------------------------------------------
# Bump whenever load_dataset / clean_labels change what they produce, so a
# cache written by older loading code is rebuilt instead of silently reused.
LOADER_VERSION = "3"


def _fingerprint(spec: DatasetSpec) -> str:
    """Changes with the loader version, the spec text, or any raw file's
    path / size / mtime (so --data-dir pointing elsewhere is a new cache)."""
    h = hashlib.sha256(f"loader-v{LOADER_VERSION}".encode())
    if spec.source is not None:
        h.update(spec.source.read_bytes())
    for f in resolve_files(spec):
        st = f.stat()
        h.update(f"{f.resolve()}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def load_cached(spec: DatasetSpec, rebuild: bool) -> tuple[pd.DataFrame, dict]:
    with file_lock(CACHE_DIR / f".{spec.name}.lock"):
        return _load_cached_unlocked(spec, rebuild)


def _load_cached_unlocked(spec: DatasetSpec, rebuild: bool) -> tuple[pd.DataFrame, dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data_path = CACHE_DIR / f"{spec.name}_clean.parquet"
    meta_path = CACHE_DIR / f"{spec.name}_clean.meta.json"
    fp = _fingerprint(spec)

    if not rebuild and data_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == fp:
                data = pd.read_parquet(data_path)
                logger.info("Reusing cleaned cache %s (%s rows)", data_path, f"{len(data):,}")
                return data, meta["report"]
            logger.info("Spec or raw files changed since the cache was built -- rebuilding")
        except Exception as exc:  # noqa: BLE001 - a bad cache is rebuilt, not fatal
            logger.warning("Cache unreadable (%s) -- rebuilding", exc)

    logger.info("Reading raw files for %s ...", spec.name)
    data, report = load_dataset(spec)
    try:
        tmp = data_path.with_suffix(".parquet.tmp")
        data.to_parquet(tmp, index=False)
        tmp.replace(data_path)
        write_json(meta_path, {"fingerprint": fp, "report": report})
        logger.info("Cleaned data cached to %s", data_path)
    except Exception as exc:  # noqa: BLE001 - caching is an optimisation only
        logger.warning("Could not write the cache (%s); continuing without it", exc)
    return data, report


# ----------------------------------------------------------------------
def prepare(data: pd.DataFrame, spec: DatasetSpec, args: argparse.Namespace):
    from src.ids2018.preprocessing import encode_labels, stratified_train_test_split

    from dgx.generic_preprocessor import GenericPreprocessor

    y = data[spec.label_col].astype(str)
    X = data.drop(columns=[spec.label_col])

    if args.max_rows and args.max_rows < len(X):
        from sklearn.model_selection import train_test_split

        X, _, y, _ = train_test_split(
            X, y, train_size=args.max_rows, stratify=y, random_state=args.seed
        )
        logger.info("Subsampled to %s rows (stratified)", f"{len(X):,}")
        # A class can fall below 2 rows after subsampling; the split would then fail.
        counts = y.value_counts()
        too_small = counts[counts < 2].index
        if len(too_small):
            logger.warning("Classes with < 2 rows after subsampling, removed: %s", list(too_small))
            keep = ~y.isin(too_small)
            X, y = X[keep], y[keep]

    X_train_df, X_test_df, y_train_s, y_test_s = stratified_train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )
    del X, y
    gc.collect()

    pre = GenericPreprocessor(categorical_cols=spec.categorical_cols, scaler_kind=args.scaler)
    X_train = pre.fit_transform(X_train_df)
    X_test = pre.transform(X_test_df)
    del X_train_df, X_test_df
    gc.collect()

    y_train, y_test, encoder = encode_labels(y_train_s, y_test_s)
    logger.info("Ready: X_train %s, X_test %s, %d classes", X_train.shape, X_test.shape,
                len(encoder.classes_))
    return X_train, X_test, y_train, y_test, pre, encoder


def save_metadata(pre, encoder, spec, report, args, y_train, y_test) -> None:
    from src.ids2018.train_ids2018 import _per_class_counts

    args.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pre, args.models_dir / "preprocessor.joblib", compress=3)
    joblib.dump(encoder, args.models_dir / "label_encoder.joblib", compress=3)
    write_json(args.models_dir / "metadata.json", {
        "dataset": spec.name,
        "spec": str(spec.source),
        "data_report": report,
        "max_rows": args.max_rows,
        "test_size": args.test_size,
        "split_protocol": "random_stratified_70_30" if args.test_size == 0.3 else
                          f"random_stratified_{round(100 * (1 - args.test_size))}_{round(100 * args.test_size)}",
        "hp_tuned": bool(args.tune),
        "random_state": args.seed,
        "scaler": args.scaler,
        "class_weighting": args.class_weighting,
        "accelerator": args.accelerator,
        "n_features": len(pre.feature_names),
        "feature_names": pre.feature_names,
        "categorical_cols": spec.categorical_cols,
        "dropped_columns": pre.dropped_columns,
        "classes": [str(c) for c in encoder.classes_],
        "per_class_n_train": _per_class_counts(y_train, encoder),
        "per_class_n_test": _per_class_counts(y_test, encoder),
    })


def _retitle_markdown(output_dir: Path, title: str) -> None:
    """The shared table writer titles every table 'CSE-CIC-IDS2018'."""
    md = output_dir / "model_comparison.md"
    if md.is_file():
        lines = md.read_text(encoding="utf-8").splitlines()
        if lines and lines[0].startswith("# "):
            lines[0] = f"# {title} — Model Comparison"
            md.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------
def run(args: argparse.Namespace) -> int:
    from src.ids2018.train_ids2018 import run_training

    spec = load_spec(args.spec, args.data_dir)
    tag = _run_tag(spec, args)
    args.output_dir = args.output_dir or DGX_RESULTS / tag
    args.models_dir = args.models_dir or DGX_MODELS / tag
    setup_logging(args.output_dir / "train.log")

    with run_status(args.output_dir / "run_status.json", dataset=spec.name,
                    models=args.models) as status:
        logger.info("=" * 70)
        logger.info("%s | models=%s | accelerator=%s | seed=%d", spec.name,
                    ",".join(args.models), args.accelerator, args.seed)
        logger.info("results -> %s | models -> %s", args.output_dir, args.models_dir)
        logger.info("=" * 70)

        if not args.dry_run:
            verify_gpu_or_raise(args.accelerator, args.gpu_devices)

        data, report = load_cached(spec, args.rebuild_cache)
        X_train, X_test, y_train, y_test, pre, encoder = prepare(data, spec, args)
        del data
        gc.collect()
        save_metadata(pre, encoder, spec, report, args, y_train, y_test)

        if args.dry_run:
            logger.info("--dry-run: data prepared, stopping before training")
            status["state_override"] = "dry_run_ok"
            return 0

        class_names = [str(c) for c in encoder.classes_]
        metrics, _ = run_training(X_train, X_test, y_train, y_test, class_names, args)
        _retitle_markdown(args.output_dir, spec.name)

        done = {m["model"] for m in metrics}
        failed = [m for m in args.models if m not in done]
        status["models_done"] = sorted(done)
        status["models_failed"] = failed
        if not done:
            status["state_override"] = "all_models_failed"
            logger.error("Every model failed -- see the log above")
            return 1
        if failed:
            status["state_override"] = "partial"
            logger.warning("Finished with failures: %s (rerun with --resume to retry only these)",
                           failed)
            return 3
        logger.info("All %d models finished", len(done))
        return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    install_sigterm_handler()
    try:
        return run(args)
    except DgxError as exc:
        logging.getLogger("dgx").error("SETUP ERROR: %s", exc)
        print(f"\nSETUP ERROR: {exc}\n", file=sys.stderr)
        return 2
    except MemoryError:
        print("\nOUT OF MEMORY while preparing data. Use --max-rows, or free RAM "
              "(other jobs on the node?).\n", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Finished models are saved; rerun with --resume.\n", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
