#!/usr/bin/env bash
# One entry point for the DGX runs. See dgx/QUICKSTART.md.
#
#   bash dgx/quickstart.sh check              # preflight + a 2-minute GPU test run
#   bash dgx/quickstart.sh run [jobs file]    # every job, in the background
#
# Needs: the project environment active, and IDS_DATA set to the folder that
# `python -m dgx.extract_datasets` extracted into.
# Optional: IDS2018_DIR (folder of the 10 original IDS2018 CSVs),
#           SMOKE_SPEC (dataset for the test run, default NF-UNSW-NB15-v3).
#
# Runs nothing as root and downloads nothing.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON="${PYTHON:-python}"
SMOKE_SPEC="${SMOKE_SPEC:-dgx/datasets/nf_unsw_nb15_v3.yaml}"

die() { echo "ERROR: $*" >&2; exit 2; }

need_env() {
  command -v "$PYTHON" >/dev/null || die "'$PYTHON' not found: run 'conda activate ids' first"
  [[ -n "${IDS_DATA:-}" ]] || die "IDS_DATA is not set: export IDS_DATA=/path/to/extracted/data"
  [[ -d "$IDS_DATA" ]] || die "IDS_DATA=$IDS_DATA is not a folder"
}

cmd_check() {
  need_env
  [[ -f "$SMOKE_SPEC" ]] || die "SMOKE_SPEC not found: $SMOKE_SPEC"
  local pf=(--dataset "$SMOKE_SPEC")
  if [[ -n "${IDS2018_DIR:-}" ]]; then pf+=(--ids2018-dir "$IDS2018_DIR"); fi

  echo "== 1/2 preflight (machine, packages, GPU, RAM, disk, data) =="
  "$PYTHON" -m dgx.preflight "${pf[@]}" || die "preflight failed: fix the [FAIL] lines above"

  echo
  echo "== 2/2 test run: 100k rows, XGBoost on GPU 0 =="
  # Its own output folders, so the test never mixes with the real results.
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON" -m dgx.train_dataset \
    --spec "$SMOKE_SPEC" --max-rows 100000 --models xgboost --accelerator gpu \
    --output-dir results/dgx/_smoke_test --models-dir models/dgx/_smoke_test \
    || die "test run failed: see results/dgx/_smoke_test/train.log"

  echo
  echo "READY. Results of the test: results/dgx/_smoke_test/model_comparison.md"
  echo "Next: cp dgx/jobs.example.txt dgx/jobs.txt, edit the paths, then"
  echo "      bash dgx/quickstart.sh run dgx/jobs.txt"
}

cmd_run() {
  need_env
  local jobs="${1:-dgx/jobs.txt}"
  [[ -f "$jobs" ]] || die "jobs file not found: $jobs (cp dgx/jobs.example.txt dgx/jobs.txt)"
  local out
  out="run_all_$(date +%Y%m%d_%H%M%S).out"
  nohup bash dgx/run_all.sh "$jobs" > "$out" 2>&1 &
  echo "Started in the background (pid $!). You can close SSH."
  echo "Progress: tail -f $out    GPUs: nvidia-smi"
  echo "Results:  results/dgx/<run>/model_comparison.md"
}

case "${1:-}" in
  check) cmd_check ;;
  run)   shift; cmd_run "$@" ;;
  *)     echo "usage: bash dgx/quickstart.sh check | run [jobs file]" >&2; exit 2 ;;
esac
