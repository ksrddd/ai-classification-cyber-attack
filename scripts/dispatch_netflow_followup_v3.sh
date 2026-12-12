#!/usr/bin/env bash
set -eu
stage=tmp/crossdataset-v3-followup
app=.venv-crossdataset/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MPLBACKEND=Agg
names=(NF-BoT-IoT-v3 NF-CSE-CIC-IDS2018-v3 NF-ToN-IoT-v3 NF-UNSW-NB15-v3)
run() {
    local key="$1"
    shift
    /usr/bin/time -v -o "$stage/$key.time" "$app" scripts/run_netflow_followup_v3.py "$@" > "$stage/$key.log" 2>&1
}
jobs=()
for name in "${names[@]}"; do
    run "metadata_$name" --metadata "$name" &
    jobs+=("$!")
done
for job in "${jobs[@]}"; do wait "$job"; done
jobs=()
for name in "${names[@]:1}"; do
    run "bot_$name" --score-bot "$name" &
    jobs+=("$!")
done
run groups --groups &
jobs+=("$!")
for job in "${jobs[@]}"; do wait "$job"; done
date -Is > "$stage/netflow_ended"
