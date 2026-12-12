#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MPLBACKEND=Agg
stage=tmp/netflow-v3
mkdir -p "$stage"
app=.venv-crossdataset/bin/python
b=NF-BoT-IoT-v3
c=NF-CSE-CIC-IDS2018-v3
t=NF-ToN-IoT-v3
u=NF-UNSW-NB15-v3

run() {
    local id="$1"
    shift
    /usr/bin/time -v -o "$stage/$id.time" "$app" scripts/run_netflow_v3.py "$stage" "$@" > "$stage/$id.log" 2>&1
}
join() {
    local fail=0
    for job in "$@"; do wait "$job" || fail=1; done
    return "$fail"
}
run_prep() {
    if [[ ! -f "$stage/$1.joblib" ]]; then run "prepare_$1" --prepare "$1"; fi
}
run_direction() {
    if [[ ! -f "$stage/$1__$2.windows.csv" ]]; then
        run "$1__$2" --direction "$1" "$2"
    fi
}
run_prep "$b" & p1=$!
run_prep "$c" & p2=$!
run_prep "$t" & p3=$!
run_prep "$u" & p4=$!
join "$p1" "$p2" "$p3" "$p4"

for source in "$b" "$c" "$t" "$u"; do
    jobs=()
    for target in "$b" "$c" "$t" "$u"; do
        if [[ "$source" != "$target" ]]; then
            run_direction "$source" "$target" &
            jobs+=("$!")
        fi
    done
    join "${jobs[@]}"
done
"$app" scripts/run_netflow_v3.py "$stage" --collect
date -Is > "$stage/finished"
