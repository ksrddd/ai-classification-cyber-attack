"""Check the DGX is ready *before* starting a run that takes hours.

Run::

    python -m dgx.preflight --ids2018-dir /data/CSE-CIC-IDS2018 \
        --dataset dgx/datasets/unsw_nb15.yaml

Every check prints PASS / WARN / FAIL with the fix next to it. The exit code
is 1 if anything FAILed, so a launcher script can refuse to start.
Nothing here trains a model; the GPU check fits a 96-row toy problem.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path

from dgx.common import (
    DGX_RESULTS,
    PROJECT_ROOT,
    free_disk_gb,
    memory_gb,
    system_snapshot,
    usable_cpus,
    visible_gpu_ids,
    write_json,
)

# Minimum versions the shared code is known to need (see requirements.txt).
REQUIRED_PACKAGES = {
    "numpy": "1.26",
    "pandas": "2.0",
    "sklearn": "1.3",
    "xgboost": "2.0",
    "lightgbm": "4.1",
    "catboost": "1.2",
    "pyarrow": "13.0",
    "joblib": "1.3",
    "yaml": "6.0",
    "matplotlib": "3.7",
    "tabulate": "0.9",  # pandas.to_markdown() needs it for the comparison table
}


@dataclass
class Check:
    name: str
    status: str  # PASS / WARN / FAIL
    detail: str
    fix: str = ""


def _version_tuple(text: str) -> tuple[int, ...]:
    out: list[int] = []
    for part in text.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


# ----------------------------------------------------------------------
def check_python() -> list[Check]:
    v = sys.version_info
    ok = v >= (3, 10)
    return [Check(
        "python", "PASS" if ok else "FAIL", f"{v.major}.{v.minor}.{v.micro} ({sys.executable})",
        "" if ok else "use Python 3.10-3.12 (conda create -n ids python=3.11)",
    )]


def check_packages() -> list[Check]:
    checks: list[Check] = []
    for module, minimum in REQUIRED_PACKAGES.items():
        try:
            mod = importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - any import failure is a FAIL
            checks.append(Check(
                f"pkg:{module}", "FAIL", f"cannot import ({type(exc).__name__}: {exc})",
                "activate the project env, or pip install -r dgx/requirements-dgx.txt",
            ))
            continue
        version = getattr(mod, "__version__", "?")
        ok = version == "?" or _version_tuple(version) >= _version_tuple(minimum)
        checks.append(Check(
            f"pkg:{module}", "PASS" if ok else "FAIL", f"{version} (need >= {minimum})",
            "" if ok else f"pip install -U '{module if module != 'sklearn' else 'scikit-learn'}>={minimum}'",
        ))
    return checks


def check_project_imports() -> list[Check]:
    """The shared modules the DGX scripts reuse must import cleanly."""
    checks: list[Check] = []
    for module in ("src.ids2018.train_ids2018", "src.ids2018.models", "src.training.gpu"):
        try:
            importlib.import_module(module)
            checks.append(Check(f"import:{module}", "PASS", "ok"))
        except Exception as exc:  # noqa: BLE001
            checks.append(Check(
                f"import:{module}", "FAIL", f"{type(exc).__name__}: {exc}",
                "run from the repository root: cd ai-classification-cyber-attack",
            ))
    return checks


def check_hardware(min_ram_gb: float, need_gpu: bool) -> list[Check]:
    checks: list[Check] = []
    cpus = usable_cpus()
    checks.append(Check("cpus", "PASS" if cpus >= 8 else "WARN", f"{cpus} usable",
                        "" if cpus >= 8 else "few cores: RF / LightGBM will be slow"))

    total, avail = memory_gb()
    if avail is None:
        checks.append(Check("ram", "WARN", "could not read", "check with `free -g`"))
    else:
        ok = avail >= min_ram_gb
        checks.append(Check(
            "ram", "PASS" if ok else "FAIL",
            f"{avail:.0f} GB free of {total:.0f} GB (need >= {min_ram_gb:.0f} GB)",
            "" if ok else "free RAM: stop other jobs (check `free -g`), or pass a lower "
            "--min-ram-gb for a sampled run",
        ))

    gpus = visible_gpu_ids()
    if not gpus:
        checks.append(Check(
            "gpus", "FAIL" if need_gpu else "WARN", "nvidia-smi sees no GPU",
            "check `nvidia-smi`; inside Docker add --gpus all; under Slurm add --gres=gpu:N",
        ))
    else:
        checks.append(Check("gpus", "PASS", f"{len(gpus)} visible: {', '.join(gpus)}"))
    return checks


_GPU_PROBE = (
    "import json; from src.training.gpu import run_gpu_acceptance; "
    "print('RESULT ' + json.dumps(run_gpu_acceptance('0'), default=str))"
)


def check_gpu_fit(gpu_ids: list[str]) -> list[Check]:
    """Prove XGBoost and CatBoost can actually fit on every visible card.

    Each card is tested in its own process with CUDA_VISIBLE_DEVICES set to
    that card alone. In-process, the shared probe's XGBoost check always lands
    on device 0, so looping over ids would have tested the first card N times.
    """
    import json
    import os
    import subprocess

    checks: list[Check] = []
    for gid in gpu_ids:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gid}
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _GPU_PROBE], cwd=PROJECT_ROOT, env=env,
                capture_output=True, text=True, timeout=600,
            )
            line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")), None)
            if line is None:
                tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no output"]
                raise RuntimeError(f"probe exited {proc.returncode}: {tail[0][:200]}")
            result = json.loads(line[len("RESULT "):])
        except Exception as exc:  # noqa: BLE001 - every failure is a FAIL line
            checks.append(Check(f"gpu{gid}:fit", "FAIL", f"{type(exc).__name__}: {exc}"))
            continue
        for name, outcome in result["checks"].items():
            if name == "nvidia_smi":
                continue
            checks.append(Check(
                f"gpu{gid}:{name}", "PASS" if outcome["passed"] else "FAIL",
                str(outcome["detail"])[:160],
                "" if outcome["passed"] else
                "driver/CUDA mismatch: compare `nvidia-smi` CUDA version with the pip wheel",
            ))
    return checks


def check_ids2018_dir(raw_dir: Path) -> list[Check]:
    if not raw_dir.is_dir():
        return [Check("ids2018:dir", "FAIL", f"{raw_dir} not found",
                      "copy the 10 daily CSVs there, or pass --ids2018-dir")]
    files = sorted(raw_dir.glob("*.csv"))
    size_gb = sum(f.stat().st_size for f in files) / 1024**3
    status = "PASS" if len(files) == 10 else "WARN" if files else "FAIL"
    return [Check(
        "ids2018:csvs", status, f"{len(files)} CSV file(s), {size_gb:.1f} GB in {raw_dir}",
        "" if status == "PASS" else "the published corpus has 10 daily CSVs (02-14 ... 03-02)",
    )]


def check_dataset_spec(spec_path: Path) -> list[Check]:
    name = f"spec:{spec_path.name}"
    try:
        from dgx.datasets_spec import load_spec, peek_columns, resolve_files
    except ImportError as exc:
        # Seen on the laptop: run with a Python that is not the project env.
        return [Check(name, "FAIL", f"cannot check, {type(exc).__name__}: {exc}",
                      "this Python lacks the project packages: activate the env first")]
    try:
        spec = load_spec(spec_path)
        files = resolve_files(spec)
        columns = peek_columns(spec, files[0])
    except Exception as exc:  # noqa: BLE001
        return [Check(name, "FAIL", f"{type(exc).__name__}: {exc}", "fix the YAML or the data path")]

    missing = [c for c in [spec.label_col] if c not in columns]
    if missing:
        return [Check(name, "FAIL", f"label column {missing[0]!r} not in {files[0].name}",
                      f"columns found: {', '.join(columns[:12])}...")]
    size_gb = sum(f.stat().st_size for f in files) / 1024**3
    return [Check(name, "PASS", f"{spec.name}: {len(files)} file(s), {size_gb:.2f} GB, "
                                f"label={spec.label_col!r}")]


def check_disk(min_free_gb: float) -> list[Check]:
    checks: list[Check] = []
    for path in (PROJECT_ROOT / "data", DGX_RESULTS):
        free = free_disk_gb(path)
        ok = free >= min_free_gb
        checks.append(Check(
            f"disk:{path.name}", "PASS" if ok else "FAIL", f"{free:.0f} GB free",
            "" if ok else f"need >= {min_free_gb:.0f} GB for caches, models and results",
        ))
    try:
        DGX_RESULTS.mkdir(parents=True, exist_ok=True)
        probe = DGX_RESULTS / ".write_test"
        probe.write_text("ok")
        probe.unlink()
        checks.append(Check("disk:writable", "PASS", str(DGX_RESULTS)))
    except OSError as exc:
        checks.append(Check("disk:writable", "FAIL", str(exc), "check folder permissions"))
    return checks


# ----------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dgx.preflight", description=__doc__.split("\n\n")[0])
    parser.add_argument("--ids2018-dir", type=Path, default=None,
                        help="folder of the 10 CSE-CIC-IDS2018 daily CSVs")
    parser.add_argument("--dataset", type=Path, action="append", default=[],
                        help="dataset YAML to validate (repeatable)")
    parser.add_argument("--min-ram-gb", type=float, default=64,
                        help="free RAM required; the full IDS2018 run needs several tens of GB")
    parser.add_argument("--min-disk-gb", type=float, default=50)
    parser.add_argument("--cpu-only", action="store_true", help="do not require a GPU")
    parser.add_argument("--skip-gpu-fit", action="store_true",
                        help="skip the per-card XGBoost/CatBoost test fit")
    args = parser.parse_args(argv)

    checks: list[Check] = []
    checks += check_python()
    checks += check_packages()
    packages_ok = all(c.status != "FAIL" for c in checks)
    if packages_ok:
        checks += check_project_imports()
    checks += check_hardware(args.min_ram_gb, need_gpu=not args.cpu_only)
    gpus = visible_gpu_ids()
    if packages_ok and gpus and not args.cpu_only and not args.skip_gpu_fit:
        checks += check_gpu_fit(gpus)
    if args.ids2018_dir is not None:
        checks += check_ids2018_dir(args.ids2018_dir)
    for spec in args.dataset:
        checks += check_dataset_spec(spec)
    checks += check_disk(args.min_disk_gb)

    width = max(len(c.name) for c in checks)
    print("\n" + "=" * 78)
    print(" DGX preflight")
    print("=" * 78)
    for c in checks:
        print(f" [{c.status:<4}] {c.name:<{width}}  {c.detail}")
        if c.fix and c.status != "PASS":
            print(f" {'':6} {'':<{width}}  -> {c.fix}")
    n_fail = sum(c.status == "FAIL" for c in checks)
    n_warn = sum(c.status == "WARN" for c in checks)
    print("=" * 78)
    print(f" {n_fail} FAIL, {n_warn} WARN, {len(checks) - n_fail - n_warn} PASS")
    print(" READY" if n_fail == 0 else " NOT READY: fix the FAIL lines above first")
    print("=" * 78 + "\n")

    write_json(DGX_RESULTS / "preflight.json", {
        "system": system_snapshot(),
        "checks": [c.__dict__ for c in checks],
        "ready": n_fail == 0,
    })
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
