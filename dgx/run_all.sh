#!/usr/bin/env bash
# Run every job in a jobs file, one job per GPU, several at once.
#
#   bash dgx/run_all.sh dgx/jobs.txt
#
# Each non-empty, non-# line of the jobs file is a python module plus its
# arguments, e.g.
#   dgx.train_dataset --spec dgx/datasets/unsw_nb15.yaml --accelerator gpu --resume
#
# Each job gets one GPU (CUDA_VISIBLE_DEVICES) and its own slice of the CPU
# cores (taskset), so 8 jobs on a DGX do not fight over the same cores.
# Logs: logs/dgx/<start time>/job<N>_<module>.log, summary at the end.
#
# Environment overrides:
#   GPUS="0,1,2,3"     which GPUs to use            (default: all nvidia-smi sees)
#   MAX_PARALLEL=4     jobs at once                  (default: number of GPUs)
#   PYTHON=python3     interpreter                   (default: python)
#   SKIP_PREFLIGHT=1   skip the readiness check      (default: run it)

set -uo pipefail

JOBS_FILE="${1:-dgx/jobs.txt}"
PYTHON="${PYTHON:-python}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || { echo "cannot cd to $REPO_ROOT"; exit 2; }

die() { echo "ERROR: $*" >&2; exit 2; }

[[ -f "$JOBS_FILE" ]] || die "jobs file not found: $JOBS_FILE (copy dgx/jobs.example.txt)"
command -v "$PYTHON" >/dev/null || die "'$PYTHON' not found; activate the environment first"
(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) \
  || die "bash >= 4.4 needed"

# ---- jobs -----------------------------------------------------------------
mapfile -t JOBS < <(sed -e 's/#.*$//' -e 's/[[:space:]]*$//' "$JOBS_FILE" | grep -v '^[[:space:]]*$')
(( ${#JOBS[@]} > 0 )) || die "no jobs in $JOBS_FILE"

# ---- GPUs -----------------------------------------------------------------
if [[ -n "${GPUS:-}" ]]; then
  IFS=',' read -r -a GPU_LIST <<< "$GPUS"
elif command -v nvidia-smi >/dev/null; then
  mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
else
  GPU_LIST=()
fi
NEEDS_GPU=0
for job in "${JOBS[@]}"; do [[ "$job" == *"--accelerator gpu"* ]] && NEEDS_GPU=1; done
if (( NEEDS_GPU )) && (( ${#GPU_LIST[@]} == 0 )); then
  die "a job asks for --accelerator gpu but no GPU is visible (nvidia-smi)"
fi
SLOTS="${MAX_PARALLEL:-${#GPU_LIST[@]}}"
(( SLOTS >= 1 )) || SLOTS=1
if (( ${#GPU_LIST[@]} > 0 && SLOTS > ${#GPU_LIST[@]} )); then
  echo "MAX_PARALLEL=$SLOTS > ${#GPU_LIST[@]} GPUs; capping so no two jobs share a GPU"
  SLOTS=${#GPU_LIST[@]}
fi

# ---- CPU slices -----------------------------------------------------------
TOTAL_CPUS=$(nproc)
PER_JOB=$(( TOTAL_CPUS / SLOTS ))
(( PER_JOB >= 1 )) || PER_JOB=1
HAVE_TASKSET=0; command -v taskset >/dev/null && HAVE_TASKSET=1

# ---- preflight ------------------------------------------------------------
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="logs/dgx/$STAMP"
mkdir -p "$LOG_DIR" || die "cannot create $LOG_DIR"

if [[ "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
  PF_ARGS=(--min-ram-gb 32)
  (( NEEDS_GPU )) || PF_ARGS+=(--cpu-only)
  echo "Running preflight (SKIP_PREFLIGHT=1 to skip) ..."
  if ! "$PYTHON" -m dgx.preflight "${PF_ARGS[@]}" 2>&1 | tee "$LOG_DIR/preflight.log"; then
    die "preflight failed -- see $LOG_DIR/preflight.log"
  fi
fi

echo "=============================================================="
echo " ${#JOBS[@]} job(s) | ${SLOTS} at once | GPUs: ${GPU_LIST[*]:-none} | ${PER_JOB} CPUs/job"
echo " logs: $LOG_DIR"
echo "=============================================================="

# ---- scheduler ------------------------------------------------------------
declare -A PID_SLOT PID_JOB
declare -a STATUS
FREE_SLOTS=()
for (( s = 0; s < SLOTS; s++ )); do FREE_SLOTS+=("$s"); done

on_interrupt() {
  echo; echo "Interrupted -- stopping running jobs (finished models stay saved; rerun with --resume)"
  for pid in "${!PID_SLOT[@]}"; do kill -INT "$pid" 2>/dev/null; done
  wait
  exit 130
}
trap on_interrupt INT TERM

reap_one() {
  local done_pid code
  wait -n -p done_pid 2>/dev/null
  code=$?
  if [[ -z "${done_pid:-}" ]]; then
    # bash < 5.1 has no -p: find the finished pid by polling.
    for pid in "${!PID_SLOT[@]}"; do
      if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; code=$?; done_pid=$pid; break; fi
    done
  fi
  if [[ -z "${done_pid:-}" ]]; then sleep 5; return; fi
  local j=${PID_JOB[$done_pid]}
  STATUS[$j]=$code
  FREE_SLOTS+=("${PID_SLOT[$done_pid]}")
  unset "PID_SLOT[$done_pid]" "PID_JOB[$done_pid]"
  echo "$(date +%H:%M:%S)  job$((j + 1)) finished, exit $code"
}

for j in "${!JOBS[@]}"; do
  while (( ${#FREE_SLOTS[@]} == 0 )); do reap_one; done
  slot=${FREE_SLOTS[0]}; FREE_SLOTS=("${FREE_SLOTS[@]:1}")

  job="${JOBS[$j]}"
  read -r -a argv <<< "$job"
  module="${argv[0]}"
  log="$LOG_DIR/job$((j + 1))_${module##*.}.log"

  first=$(( slot * PER_JOB )); last=$(( first + PER_JOB - 1 ))
  prefix=()
  (( HAVE_TASKSET )) && prefix=(taskset -c "${first}-${last}")
  gpu="${GPU_LIST[$slot]:-}"

  echo "$(date +%H:%M:%S)  job$((j + 1)) start | GPU ${gpu:-none} | CPUs ${first}-${last} | $job"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export OMP_NUM_THREADS="$PER_JOB" MKL_NUM_THREADS="$PER_JOB" OPENBLAS_NUM_THREADS="$PER_JOB"
    export PYTHONUNBUFFERED=1
    exec "${prefix[@]}" "$PYTHON" -m "${argv[@]}"
  ) > "$log" 2>&1 &
  PID_SLOT[$!]=$slot
  PID_JOB[$!]=$j
done
while (( ${#PID_SLOT[@]} > 0 )); do reap_one; done

# ---- summary --------------------------------------------------------------
explain() {
  case "$1" in
    0) echo "ok" ;; 3) echo "PARTIAL: some models failed (rerun with --resume)" ;;
    1) echo "FAILED: every model failed" ;; 2) echo "SETUP ERROR: see log" ;;
    130) echo "interrupted" ;; 137) echo "KILLED (out of memory?)" ;;
    *) echo "FAILED (exit $1)" ;;
  esac
}
echo "=============================================================="
worst=0
for j in "${!JOBS[@]}"; do
  code=${STATUS[$j]:-255}
  printf ' job%-3s %-48s %s\n' "$((j + 1))" "$(explain "$code")" "${JOBS[$j]:0:60}"
  (( code != 0 )) && worst=1
done
echo " logs: $LOG_DIR"
echo "=============================================================="
exit $worst
