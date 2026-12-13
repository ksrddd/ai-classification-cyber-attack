#!/usr/bin/env bash
# Run offline from the repository root with the verified v4 and corpus artifacts.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python_bin="${CROSSDATASET_PYTHON:-.venv-crossdataset/bin/python}"
out="results/crossdataset/testbed_loto_v5"
datasets=(ids2017 ids2018 cic_unsw_nb15 NF-BoT-IoT-v3 NF-CSE-CIC-IDS2018-v3 NF-ToN-IoT-v3 NF-UNSW-NB15-v3)
mkdir -p "$out"
sha256sum -c "$out/plan.sha256"
"$python_bin" -m scripts.prepare_testbed_loto_v5 before
trap '"$python_bin" -m scripts.prepare_testbed_loto_v5 after' EXIT
printf '%s\n' "${datasets[@]}" | xargs -P 3 -n 1 "$python_bin" -m scripts.prepare_testbed_loto_v5 > "$out/prepare.log" 2>&1
printf '%s\n' "${datasets[@]}" | xargs -P 3 -n 1 "$python_bin" -m scripts.score_testbed_loto_v5 fit > "$out/fit.log" 2>&1
printf '%s\n' "${datasets[@]}" | xargs -P 3 -n 1 "$python_bin" -m scripts.score_testbed_loto_v5 score > "$out/score.log" 2>&1
"$python_bin" -m scripts.evaluate_testbed_loto_v5 > "$out/evaluate.log" 2>&1
"$python_bin" -m scripts.audit_testbed_loto_v5 > "$out/audit.log" 2>&1
