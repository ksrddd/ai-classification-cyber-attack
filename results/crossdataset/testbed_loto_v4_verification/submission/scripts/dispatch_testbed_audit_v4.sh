#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
w=tmp/testbed_loto_v4
app=.venv-crossdataset/bin/python
groups=("ids2017 ids2018 cic_unsw_nb15" "NF-BoT-IoT-v3 NF-CSE-CIC-IDS2018-v3 NF-ToN-IoT-v3 NF-UNSW-NB15-v3")
for group in "${groups[@]}"; do
 jobs=()
 for dataset in $group; do
  if [[ ! -f "$w/$dataset.cohort.joblib" ]]; then
   /usr/bin/time -v -o "$w/$dataset.audit.time" "$app" scripts/audit_testbed_loto_v4.py "$dataset" > "$w/$dataset.audit.log" 2>&1 &
   jobs+=("$!")
  fi
 done
 bad=0
 for job in "${jobs[@]}"; do wait "$job" || bad=1; done
 ((bad==0)) || exit 1
done
"$app" scripts/audit_testbed_loto_v4.py collect
date -Is > "$w/audit_ended"
