"""Extract the Drive "Dataset" folder into the layout the dataset specs expect.

Run on the DGX after copying the Drive folder over::

    python -m dgx.extract_datasets --src /data/Dataset --dest /data/ids --list
    python -m dgx.extract_datasets --src /data/Dataset --dest /data/ids --dry-run
    python -m dgx.extract_datasets --src /data/Dataset --dest /data/ids
    export IDS_DATA=/data/ids          # the specs read ${IDS_DATA}

Layout produced under ``--dest`` (one folder per spec family)::

    cicids2017/            csv_original copied        -> cicids2017_full.yaml
    cicids2017_improved/   CICIDS2017_improved.zip    -> cicids2017_improved.yaml
    cicids2018_improved/   CSECICIDS2018_improved.zip -> cicids2018_improved.yaml
    cicddos2019/01-12/     CSV-01-12.zip              -> cicddos2019_0112.yaml
    cicddos2019/03-11/     CSV-03-11.zip              -> cicddos2019_0311.yaml
    ciciot2023/            MERGED_CSV.zip             -> ciciot2023.yaml
    nf_v3/<name>/          NF-*-v3.zip (BagIt)        -> nf_*_v3.yaml
    unsw_nb15/             UNSW-NB15 CSV zip          -> unsw_nb15*.yaml
    ton_iot/               ToN_IoT train/test zip     -> ton_iot_network.yaml

The original IDS2018 CSVs are not handled here: ``train_ids2018_full`` reads
them straight from ``csv_original`` via ``--raw-dir``.

Safe to rerun: a finished item is skipped (``.extracted.json`` marker), an
interrupted one is redone from scratch, because each item is unpacked into a
temporary folder and only renamed into place once complete. Every member's
CRC is checked while extracting (``zipfile`` does this on read); ``--verify``
additionally checks the SHA-1 manifests that ship inside the NF-v3 zips.

Exit codes: 0 all requested items ready, 1 some failed, 2 setup error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from dgx.common import DgxError, free_disk_gb, install_sigterm_handler, setup_logging

logger = logging.getLogger("dgx.extract")

MARKER = ".extracted.json"
_JUNK = re.compile(r"(^|/)(desktop\.ini|\.~lock\..*#|__MACOSX/.*|\.DS_Store)$", re.IGNORECASE)


@dataclass(frozen=True)
class Item:
    key: str        # what --only takes
    kind: str       # "zip" or "copy"
    src: str        # relative to --src
    dest: str       # relative to --dest
    specs: str      # which YAML files use it (shown by --list)
    flatten: str = ""  # zip prefix to strip, so files land directly in dest


PLAN: list[Item] = [
    Item("cicids2017", "copy", "01_CICIDS2017/csv_original", "cicids2017",
         "cicids2017_full.yaml"),
    Item("cicids2017_improved", "zip",
         "01_CICIDS2017/csv_improved_CNS2022/CICIDS2017_improved.zip",
         "cicids2017_improved", "cicids2017_improved.yaml"),
    Item("cicids2018_improved", "zip",
         "02_CSE-CIC-IDS2018/csv_improved_CNS2022/CSECICIDS2018_improved.zip",
         "cicids2018_improved", "cicids2018_improved.yaml"),
    Item("cicddos2019_0112", "zip", "03_CIC-DDoS2019/CIC-DDoS2019_CSV-01-12.zip",
         "cicddos2019/01-12", "cicddos2019_0112.yaml", flatten="01-12/"),
    Item("cicddos2019_0311", "zip", "03_CIC-DDoS2019/CIC-DDoS2019_CSV-03-11.zip",
         "cicddos2019/03-11", "cicddos2019_0311.yaml", flatten="03-11/"),
    Item("ciciot2023", "zip", "04_CICIoT2023/CICIoT2023_MERGED_CSV.zip",
         "ciciot2023", "ciciot2023.yaml"),
    Item("nf_unsw_nb15_v3", "zip", "05_UQ_NetFlow_v3/NF-UNSW-NB15-v3.zip",
         "nf_v3/unsw_nb15", "nf_unsw_nb15_v3.yaml"),
    Item("nf_ton_iot_v3", "zip", "05_UQ_NetFlow_v3/NF-ToN-IoT-v3.zip",
         "nf_v3/ton_iot", "nf_ton_iot_v3.yaml"),
    Item("nf_bot_iot_v3", "zip", "05_UQ_NetFlow_v3/NF-BoT-IoT-v3.zip",
         "nf_v3/bot_iot", "nf_bot_iot_v3.yaml"),
    Item("nf_cicids2018_v3", "zip", "05_UQ_NetFlow_v3/NF-CSE-CIC-IDS2018-v3.zip",
         "nf_v3/cicids2018", "nf_cicids2018_v3.yaml"),
    Item("unsw_nb15", "zip", "06_UNSW-NB15/UNSW-NB15_CSV-Files_and_ReadMe.zip",
         "unsw_nb15", "unsw_nb15.yaml, unsw_nb15_full.yaml"),
    Item("ton_iot", "zip", "07_ToN_IoT/ToN_IoT_Train_Test_datasets_and_ReadMe.zip",
         "ton_iot", "ton_iot_network.yaml"),
]
BY_KEY = {item.key: item for item in PLAN}


# ----------------------------------------------------------------------
# Sizes and markers
# ----------------------------------------------------------------------
def _source_stamp(path: Path) -> dict:
    st = path.stat()
    return {"source": str(path), "size": st.st_size, "mtime": int(st.st_mtime)}


def _copy_files(src_dir: Path) -> list[Path]:
    return sorted(
        p for p in src_dir.rglob("*")
        if p.is_file() and not _JUNK.search(p.relative_to(src_dir).as_posix())
    )


def needed_bytes(item: Item, src_root: Path) -> int:
    """Bytes the item will occupy once extracted / copied."""
    src = src_root / item.src
    if item.kind == "copy":
        return sum(p.stat().st_size for p in _copy_files(src))
    with zipfile.ZipFile(src) as zf:
        return sum(i.file_size for i in zf.infolist()
                   if not i.is_dir() and not _JUNK.search(i.filename))


def is_done(item: Item, src_root: Path, dest_root: Path) -> bool:
    marker = dest_root / item.dest / MARKER
    if not marker.is_file():
        return False
    try:
        recorded = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    src = src_root / item.src
    if item.kind == "zip" and src.is_file():
        stamp = _source_stamp(src)
        return recorded.get("size") == stamp["size"]
    return recorded.get("state") == "complete"


# ----------------------------------------------------------------------
# Extraction
# ----------------------------------------------------------------------
def _safe_target(base: Path, member: str, flatten: str) -> Path | None:
    """Where a member goes, or None to skip it. Refuses paths that escape ``base``."""
    name = member.replace("\\", "/")
    if flatten and name.startswith(flatten):
        name = name[len(flatten):]
    if not name or name.endswith("/") or _JUNK.search(name):
        return None
    parts = PurePosixPath(name).parts
    if name.startswith("/") or ".." in parts or (parts and ":" in parts[0]):
        raise DgxError(f"unsafe path in zip: {member!r}")
    target = (base / Path(*parts)).resolve()
    # is_relative_to, not a string prefix: "/x/tmp" is a prefix of "/x/tmp2".
    if not target.is_relative_to(base.resolve()):
        raise DgxError(f"unsafe path in zip: {member!r}")
    return target


def extract_zip(item: Item, src: Path, tmp: Path) -> dict:
    files = 0
    total = 0
    started = time.monotonic()
    with zipfile.ZipFile(src) as zf:
        members = [i for i in zf.infolist() if not i.is_dir()]
        for n, info in enumerate(members, start=1):
            target = _safe_target(tmp, info.filename, item.flatten)
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Reading through zf.open checks the CRC; a corrupt member raises
            # BadZipFile here instead of leaving a silently damaged CSV.
            with zf.open(info) as fin, open(target, "wb") as fout:
                shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
            files += 1
            total += info.file_size
            if info.file_size > 200e6 or n == len(members):
                logger.info("    [%d/%d] %-55s %8.1f MB", n, len(members),
                            info.filename[-55:], info.file_size / 1e6)
    return {"files": files, "bytes": total, "seconds": round(time.monotonic() - started, 1)}


def copy_dir(src: Path, tmp: Path) -> dict:
    files = 0
    total = 0
    for path in _copy_files(src):
        target = tmp / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if target.stat().st_size != path.stat().st_size:
            raise DgxError(f"size mismatch after copying {path.name}")
        files += 1
        total += path.stat().st_size
        logger.info("    copied %-50s %8.1f MB", path.name, path.stat().st_size / 1e6)
    if files == 0:
        raise DgxError(f"no files to copy in {src}")
    return {"files": files, "bytes": total}


def verify_bagit(folder: Path) -> int:
    """Check every manifest-sha1.txt under ``folder``. Returns files verified."""
    manifests = list(folder.rglob("manifest-sha1.txt"))
    checked = 0
    for manifest in manifests:
        bag = manifest.parent
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, rel = line.split(maxsplit=1)
            path = (bag / rel.strip()).resolve()
            # The manifest comes from the zip: it may only name files in its bag.
            if not path.is_relative_to(bag.resolve()):
                raise DgxError(f"BagIt: {rel} in {manifest} points outside the bag")
            if not path.is_file():
                raise DgxError(f"BagIt: {rel} listed in {manifest.name} is missing")
            h = hashlib.sha1()
            with open(path, "rb") as fh:
                for block in iter(lambda: fh.read(16 * 1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest().lower() != expected.lower():
                raise DgxError(f"BagIt: SHA-1 mismatch for {rel} (corrupt download?)")
            checked += 1
            logger.info("    sha1 ok  %s", rel)
    return checked


def process(item: Item, src_root: Path, dest_root: Path, verify: bool) -> dict:
    src = src_root / item.src
    final = dest_root / item.dest
    tmp = final.parent / f".partial_{final.name}"
    if tmp.exists():
        logger.info("  removing leftover from an interrupted run: %s", tmp)
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    try:
        info = extract_zip(item, src, tmp) if item.kind == "zip" else copy_dir(src, tmp)
        if verify:
            info["sha1_verified"] = verify_bagit(tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    marker = {"state": "complete", **info}
    if item.kind == "zip":
        marker.update(_source_stamp(src))
    (tmp / MARKER).write_text(json.dumps(marker, indent=2), encoding="utf-8")
    # The old copy is removed only now, after the new one is complete and
    # verified, so a failed --force run never leaves the item missing.
    if final.exists():
        logger.info("  replacing previous %s", final)
        shutil.rmtree(final)
    os.replace(tmp, final)
    return marker


# ----------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    default_dest = os.environ.get("IDS_DATA")
    p = argparse.ArgumentParser(prog="dgx.extract_datasets",
                                description="Extract the Drive Dataset folder for the specs")
    p.add_argument("--src", type=Path, required=False,
                   help="the copied Drive folder that contains 01_CICIDS2017, 02_..., ...")
    p.add_argument("--dest", type=Path, default=Path(default_dest) if default_dest else None,
                   help="where to extract (default: $IDS_DATA)")
    p.add_argument("--only", nargs="+", metavar="KEY", choices=sorted(BY_KEY),
                   help="extract only these items (see --list)")
    p.add_argument("--list", action="store_true", help="show the items and exit")
    p.add_argument("--dry-run", action="store_true", help="show what would happen and exit")
    p.add_argument("--verify", action="store_true",
                   help="also check the SHA-1 manifests inside the NF-v3 zips (slow)")
    p.add_argument("--force", action="store_true", help="redo items already extracted")
    args = p.parse_args(argv)

    setup_logging()
    install_sigterm_handler()
    if args.list:
        print(f"\n {'KEY':<22} {'KIND':<5} {'USED BY':<38} SOURCE")
        for item in PLAN:
            print(f" {item.key:<22} {item.kind:<5} {item.specs:<38} {item.src}")
        print()
        return 0
    if args.src is None or args.dest is None:
        p.error("--src and --dest are required (or set IDS_DATA for --dest)")

    try:
        if not args.src.is_dir():
            raise DgxError(f"--src {args.src} is not a folder")
        args.dest.mkdir(parents=True, exist_ok=True)

        items = [BY_KEY[k] for k in args.only] if args.only else PLAN
        todo: list[tuple[Item, int]] = []
        skipped_missing: list[str] = []
        print(f"\n {'KEY':<22} {'STATUS':<10} {'SIZE':>10}")
        for item in items:
            src = args.src / item.src
            if not src.exists():
                if args.only:
                    raise DgxError(f"{item.key}: source not found: {src}")
                skipped_missing.append(item.key)
                print(f" {item.key:<22} {'missing':<10} {'-':>10}")
                continue
            if not args.force and is_done(item, args.src, args.dest):
                print(f" {item.key:<22} {'done':<10} {'-':>10}")
                continue
            try:
                size = needed_bytes(item, args.src)
            except zipfile.BadZipFile as exc:
                raise DgxError(f"{item.key}: {src.name} is not a valid zip ({exc}); "
                               "re-download it from the Drive") from exc
            todo.append((item, size))
            print(f" {item.key:<22} {'pending':<10} {size / 1e9:>8.1f} GB")

        need_gb = sum(s for _, s in todo) / 1e9
        free_gb = free_disk_gb(args.dest)
        print(f"\n To extract: {len(todo)} item(s), {need_gb:.1f} GB | free at {args.dest}: "
              f"{free_gb:.1f} GB\n")
        # 10% headroom: the temporary folder and the final one share the disk
        # only by rename, but other jobs keep writing while this runs.
        if need_gb * 1.1 > free_gb:
            raise DgxError(f"not enough disk: need ~{need_gb * 1.1:.0f} GB, free {free_gb:.0f} GB. "
                           "Use --only to extract fewer items, or another --dest")
        if args.dry_run or not todo:
            if skipped_missing:
                logger.warning("Not in --src (skipped): %s", ", ".join(skipped_missing))
            return 0
    except DgxError as exc:
        print(f"\nSETUP ERROR: {exc}\n", file=sys.stderr)
        return 2

    failed: list[str] = []
    for item, size in todo:
        logger.info("=" * 70)
        logger.info("%s  (%.1f GB) -> %s", item.key, size / 1e9, args.dest / item.dest)
        try:
            marker = process(item, args.src, args.dest, verify=args.verify)
            logger.info("  done: %d file(s)%s", marker["files"],
                        f", {marker['sha1_verified']} SHA-1 verified"
                        if marker.get("sha1_verified") else "")
        except KeyboardInterrupt:
            logger.error("Interrupted during %s; it will be redone on the next run", item.key)
            return 130
        except (DgxError, zipfile.BadZipFile, OSError) as exc:
            logger.error("  FAILED %s: %s: %s", item.key, type(exc).__name__, exc)
            failed.append(item.key)

    logger.info("=" * 70)
    if skipped_missing:
        logger.warning("Not in --src (skipped): %s", ", ".join(skipped_missing))
    if failed:
        logger.error("Failed: %s -- rerun the same command to retry only these", ", ".join(failed))
        return 1
    logger.info("All requested items ready under %s", args.dest)
    logger.info("Next: export IDS_DATA=%s", args.dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
