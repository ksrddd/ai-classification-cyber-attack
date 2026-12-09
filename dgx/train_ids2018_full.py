"""CSE-CIC-IDS2018 on every usable row instead of a 300k / 500k sample.

Run::

    python -m dgx.train_ids2018_full --raw-dir /data/CSE-CIC-IDS2018 \
        --split temporal --accelerator gpu --resume

This is a thin wrapper around ``src.ids2018.train_ids2018`` -- the exact code
behind the published 300k/500k results. It only:

1. counts the usable rows in the corpus (from the cached label index), and
   passes that count as ``--sample-size``, so "the sample" is the corpus;
2. sends results to ``results/dgx/ids2018_full_*`` so nothing under
   ``results/ids2018`` (the friend's bundles) is touched;
3. writes ``run_status.json`` so a finished, failed or killed run is obvious.

Any other flag (``--split``, ``--tune``, ``--models``, ...) is passed through
unchanged; ``python -m src.ids2018.train_ids2018 --help`` lists them.
``--plan-only`` prints the row count and the final command, and exits.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from dgx.common import (
    DGX_MODELS,
    DGX_RESULTS,
    DgxError,
    file_lock,
    install_sigterm_handler,
    run_status,
    setup_logging,
)

logger = logging.getLogger("dgx.ids2018_full")

# Flags this wrapper owns; passing them through would contradict "full".
_OWNED = {"--sample-size", "--sampling", "--output-dir", "--models-dir", "--raw-dir"}


def count_usable_rows(raw_dir: Path, index_cache: Path, chunksize: int) -> tuple[int, dict]:
    """Rows with a recognised label, i.e. what a 'full' sample can draw from."""
    from src.ids2018.data_loader import load_index, save_index, scan_labels
    from src.ids2018.train_ids2018 import discover_csvs

    try:
        files = discover_csvs(raw_dir)
    except FileNotFoundError as exc:
        raise DgxError(str(exc)) from exc
    if len(files) != 10:
        logger.warning("Expected the 10 daily CSVs, found %d -- 'full' means these files only",
                       len(files))

    index = load_index(index_cache, files)
    if index is None:
        logger.info("Scanning labels of %d files (one pass, cached afterwards) ...", len(files))
        index = scan_labels(files, chunksize=chunksize)
        save_index(index, index_cache)

    codes = index.codes
    valid = codes >= 0
    per_class = {
        str(index.classes[c]): int(n)
        for c, n in zip(*np.unique(codes[valid], return_counts=True))
    }
    return int(valid.sum()), per_class


def prebuild_full_cache(args: argparse.Namespace, n_rows: int) -> None:
    """Write the full-corpus Parquet once, under the lock, before training.

    The shared trainer would build it too, but two parallel jobs would then
    write the same file at the same moment. Built here, the trainer simply
    finds a cache of the right length and reuses it.
    """
    from src.ids2018.config import MIN_PER_CLASS, RANDOM_STATE, sample_cache_path
    from src.ids2018.train_ids2018 import load_or_build_sample

    cache = sample_cache_path(n_rows)
    if cache.is_file():
        logger.info("Full-corpus cache already present: %s", cache)
        return
    logger.info("Building the full-corpus cache %s (one time, several minutes) ...", cache)
    ns = argparse.Namespace(
        sample_cache=cache, rebuild_sample=False, sample_size=n_rows,
        raw_dir=args.raw_dir, index_cache=args.index_cache, chunksize=args.chunksize,
        sampling="nested", min_per_class=MIN_PER_CLASS, seed=RANDOM_STATE,
    )
    frame = load_or_build_sample(ns)
    del frame


def _passthrough_values(passthrough: list[str], flag: str) -> list[str] | None:
    """Values given to ``flag`` (``--flag a b`` or ``--flag=a``), None if absent."""
    for i, arg in enumerate(passthrough):
        if arg.startswith(flag + "="):
            return [arg.split("=", 1)[1]]
        if arg == flag:
            values = []
            for nxt in passthrough[i + 1:]:
                if nxt.startswith("--"):
                    break
                values.append(nxt)
            return values
    return None


def build_argv(args: argparse.Namespace, passthrough: list[str], n_rows: int) -> list[str]:
    tag = "ids2018_full"
    if (_passthrough_values(passthrough, "--split") or [""])[0] == "temporal":
        tag += "_temporal"
    if _passthrough_values(passthrough, "--tune") is not None:
        tag += "_tuned"
    out = args.output_dir or DGX_RESULTS / tag
    mdl = args.models_dir or DGX_MODELS / tag
    return [
        "--raw-dir", str(args.raw_dir),
        "--sample-size", str(n_rows),
        "--sampling", "nested",
        "--output-dir", str(out),
        "--models-dir", str(mdl),
        *passthrough,
    ]


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """This wrapper's own flags, and the rest to pass to the shared trainer."""
    from src.ids2018.config import CHUNKSIZE, INDEX_CACHE

    p = argparse.ArgumentParser(
        prog="dgx.train_ids2018_full",
        description="IDS2018 on every usable row (other flags go to src.ids2018.train_ids2018)",
        # Without this, argparse reads the trainer's --models as an
        # abbreviation of --models-dir (found on the laptop test).
        allow_abbrev=False,
    )
    p.add_argument("--raw-dir", type=Path, required=True, help="folder of the 10 daily CSVs")
    p.add_argument("--index-cache", type=Path, default=INDEX_CACHE)
    p.add_argument("--chunksize", type=int, default=CHUNKSIZE)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--plan-only", action="store_true", help="print the plan and exit")
    args, passthrough = p.parse_known_args(argv)

    clash = sorted(_OWNED & {a.split("=")[0] for a in passthrough})
    if clash:
        p.error(f"{', '.join(clash)} is set by this wrapper; remove it")
    return args, passthrough


def main(argv: list[str] | None = None) -> int:
    args, passthrough = parse_args(argv)
    if "--index-cache" not in passthrough:
        passthrough += ["--index-cache", str(args.index_cache)]
    if "--chunksize" not in passthrough:
        passthrough += ["--chunksize", str(args.chunksize)]

    setup_logging()
    lock = args.index_cache.parent / ".ids2018_full.lock"
    try:
        with file_lock(lock):
            n_rows, per_class = count_usable_rows(args.raw_dir, args.index_cache, args.chunksize)
            if not args.plan_only:
                prebuild_full_cache(args, n_rows)
    except DgxError as exc:
        print(f"\nSETUP ERROR: {exc}\n", file=sys.stderr)
        return 2

    target_argv = build_argv(args, passthrough, n_rows)
    logger.info("Usable rows: %s across %d classes", f"{n_rows:,}", len(per_class))
    for name, n in sorted(per_class.items(), key=lambda kv: -kv[1]):
        logger.info("  %-26s %12s", name, f"{n:,}")
    logger.info("Command: python -m src.ids2018.train_ids2018 %s", " ".join(target_argv))
    if args.plan_only:
        return 0

    out_dir = Path(target_argv[target_argv.index("--output-dir") + 1])
    # Configure the log file here: the shared trainer's own basicConfig is a
    # no-op once logging is set up, so without this its log file is lost.
    setup_logging(out_dir / "train_ids2018.log")
    from src.ids2018 import train_ids2018
    from src.ids2018.config import MODEL_NAMES

    requested = _passthrough_values(passthrough, "--models") or list(MODEL_NAMES)

    with run_status(out_dir / "run_status.json", dataset="CSE-CIC-IDS2018 (full)",
                    usable_rows=n_rows, per_class_rows=per_class) as status:
        try:
            code = train_ids2018.main(target_argv)
        except MemoryError:
            status["state_override"] = "out_of_memory"
            print("\nOUT OF MEMORY. Check `free -g` for other jobs on the node, or run the "
                  "500k ladder instead.\n", file=sys.stderr)
            return 2
        except RuntimeError as exc:
            # The shared trainer raises RuntimeError for a failed GPU check.
            status["state_override"] = "setup_error"
            status["error"] = str(exc)
            print(f"\nSETUP ERROR: {exc}\n", file=sys.stderr)
            return 2
        if code != 0:
            status["state_override"] = "all_models_failed"
            return code
        # The shared trainer returns 0 even when only some models finished.
        missing = [m for m in requested if not (out_dir / m / "metrics.json").is_file()]
        status["models_failed"] = missing
        if missing:
            status["state_override"] = "partial"
            logger.warning("Finished with failures: %s (rerun with --resume)", missing)
            return 3
        return 0


def _entry() -> int:
    install_sigterm_handler()
    try:
        return main()
    except KeyboardInterrupt:
        print("\nInterrupted. Finished models are saved; rerun with --resume.\n", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(_entry())
