#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MPLBACKEND=Agg
w=tmp/testbed_loto_v4
app=.venv-crossdataset/bin/python
cic=(ids2017 ids2018 cic_unsw_nb15)
nf=(NF-BoT-IoT-v3 NF-CSE-CIC-IDS2018-v3 NF-ToN-IoT-v3 NF-UNSW-NB15-v3)
run() {
 local label="$1"
 shift
 /usr/bin/time -v -o "$w/$label.score.time" "$app" scripts/run_testbed_loto_v4.py "$@" > "$w/$label.score.log" 2>&1
}
join() {
 local bad=0
 for job in "$@"; do wait "$job" || bad=1; done
 return "$bad"
}
for family in cic nf; do
 declare -n data="$family"
 jobs=()
 for d in "${data[@]}"; do
  if [[ ! -f "$w/$d.model.joblib" ]]; then
   run "fit_$d" --fit "$d" &
   jobs+=("$!")
  fi
 done
 join "${jobs[@]}"
 unset -n data
done
for family in cic nf; do
 declare -n data="$family"
 for source in "${data[@]}"; do
  jobs=()
  for target in "${data[@]}"; do
   if [[ "$source" != "$target" && ! -f "$w/${source}__${target}.truth.csv" ]]; then
    run "${source}__${target}" --direction "$source" "$target" &
    jobs+=("$!")
   fi
  done
  join "${jobs[@]}"
 done
 unset -n data
done
"$app" scripts/run_testbed_loto_v4.py --collect
date -Is > "$w/score_ended"
