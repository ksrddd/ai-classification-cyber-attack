"""Helpers shared by the DGX entry points: logging, hardware facts, run status.

Nothing here imports a training library at module load, so ``preflight`` can
report a missing package instead of crashing on the import.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DGX_RESULTS = PROJECT_ROOT / "results" / "dgx"
DGX_MODELS = PROJECT_ROOT / "models" / "dgx"

logger = logging.getLogger("dgx")


class DgxError(RuntimeError):
    """A problem the user can fix: bad path, bad spec, missing package.

    Raised instead of a bare exception so the entry points can print one
    clear line (and the fix) rather than a stack trace.
    """


# ----------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------
def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> None:
    """Log to stdout and, when given, to a file. Safe to call twice."""
    # A console that cannot encode a character (Windows cp874, say) must not
    # turn a log line into a logging error; the file log is always UTF-8.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


# ----------------------------------------------------------------------
# Hardware facts (no psutil: it is not in the project's requirements)
# ----------------------------------------------------------------------
def usable_cpus() -> int:
    """CPUs this process may run on.

    Respects ``taskset``/cgroup affinity on Linux, which is how ``run_all.sh``
    gives each parallel job its own slice of the DGX's cores. joblib's
    ``n_jobs=-1`` reads the same affinity, so the models follow it too.
    """
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def memory_gb() -> tuple[float | None, float | None]:
    """(total, available) RAM in GB, or (None, None) when it cannot be read."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values: dict[str, int] = {}
        for line in meminfo.read_text().splitlines():
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                values[key] = int(parts[0])  # kB
        total = values.get("MemTotal")
        avail = values.get("MemAvailable")
        return (
            total / 1024**2 if total else None,
            avail / 1024**2 if avail else None,
        )
    if sys.platform == "win32":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemStatus()
            status.dwLength = ctypes.sizeof(_MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / 1024**3, status.ullAvailPhys / 1024**3
        except Exception:  # noqa: BLE001 - best effort only
            return None, None
    return None, None


def free_disk_gb(path: Path) -> float:
    """Free space on the filesystem that holds ``path`` (or its nearest parent)."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1024**3


def visible_gpu_ids() -> list[str]:
    """GPUs this process may use, as values for CUDA_VISIBLE_DEVICES.

    With CUDA_VISIBLE_DEVICES set (by Slurm, or by run_all.sh) these are its
    entries, which may be indices or GPU UUIDs; otherwise nvidia-smi's
    indices. Inside a process CUDA renumbers the visible cards from 0, so the
    n-th entry here is device ``n`` for XGBoost and CatBoost.
    """
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        ids: list[str] = []
        for entry in env.split(","):
            entry = entry.strip()
            if not entry or entry == "-1":
                break  # CUDA stops enumerating at the first invalid entry
            ids.append(entry)
        return ids
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def system_snapshot() -> dict[str, Any]:
    """Facts worth keeping next to every result, for reproducibility."""
    total, avail = memory_gb()
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpus_usable": usable_cpus(),
        "ram_total_gb": round(total, 1) if total else None,
        "ram_available_gb": round(avail, 1) if avail else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


# ----------------------------------------------------------------------
# Run status file
# ----------------------------------------------------------------------
def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write atomically: a crash mid-write never leaves half a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


@contextmanager
def run_status(path: Path, **info: Any) -> Iterator[dict[str, Any]]:
    """Record ``running`` -> ``finished`` / ``failed`` / ``interrupted`` in ``path``.

    The status file is what you check after logging back into the DGX: one
    look tells you whether a job ended cleanly and, if not, why.
    """
    status: dict[str, Any] = {
        "state": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "argv": sys.argv,
        "system": system_snapshot(),
        **info,
    }
    write_json(path, status)
    t0 = time.perf_counter()
    try:
        yield status
        status["state"] = status.get("state_override", "finished")
    except KeyboardInterrupt:
        status["state"] = "interrupted"
        raise
    except BaseException as exc:
        status["state"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["traceback"] = traceback.format_exc()
        raise
    finally:
        status.pop("state_override", None)
        status["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        status["wall_minutes"] = round((time.perf_counter() - t0) / 60, 2)
        write_json(path, status)


@contextmanager
def file_lock(path: Path, timeout_s: float = 6 * 3600) -> Iterator[None]:
    """Exclusive lock across processes, so parallel jobs never build one cache twice.

    Two jobs on the same dataset (say stratified and temporal IDS2018 on two
    GPUs) would otherwise both write the same Parquet cache at once and leave
    a corrupt file. The second job waits here, then finds the cache ready.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    try:
        try:
            import fcntl
        except ImportError:  # Windows: single-user laptop runs, no lock needed
            yield
            return
        deadline = time.monotonic() + timeout_s
        announced = False
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not announced:
                    logger.info("Waiting for another job to finish building %s ...", path.stem)
                    announced = True
                if time.monotonic() > deadline:
                    raise DgxError(f"timed out waiting for lock {path}")
                time.sleep(10)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        handle.close()


def install_sigterm_handler() -> None:
    """Make SIGTERM end a run the way Ctrl+C does.

    run_all.sh stops its jobs with SIGTERM (a background job ignores SIGINT,
    and Python then never installs its Ctrl+C handler), and Slurm sends
    SIGTERM at the time limit. Raised as KeyboardInterrupt, the signal makes
    the job record 'interrupted' in run_status.json and keep the models it
    already finished, instead of vanishing without a status.
    """
    import signal

    if not hasattr(signal, "SIGTERM"):
        return

    def _handler(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    try:
        signal.signal(signal.SIGTERM, _handler)
    except ValueError:  # not the main thread: leave the default behaviour
        pass


def verify_gpu_or_raise(accelerator: str, gpu_devices: str) -> None:
    """Run the project's CUDA acceptance check; never fall back to CPU silently."""
    if accelerator != "gpu":
        return
    from src.training.gpu import run_gpu_acceptance

    result = run_gpu_acceptance(gpu_devices)
    for check, outcome in result["checks"].items():
        logger.info("  %-18s %s | %s", check, "PASS" if outcome["passed"] else "FAIL", outcome["detail"])
    if not result["passed"]:
        raise DgxError(
            "GPU check failed. Run `python -m dgx.preflight` to see which part is "
            "missing, or rerun with --accelerator cpu."
        )
