#!/usr/bin/env bash
set -u
parts=/tmp/crossdataset-v2-parts
app=.venv-crossdataset/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg

score() {
    local source="$1" target="$2" name="$1_to_$2"
    /usr/bin/time -v -o "$parts/$name.time" "$app" scripts/run_crossdataset_windows_v2.py \
        --parts "$parts" --direction "$source" "$target" > "$parts/$name.log" 2>&1
}

run_group() {
    score "$1" "$2" & p1=$!
    score "$3" "$4" & p2=$!
    score "$5" "$6" & p3=$!
    local status=0
    wait "$p1" || status=1
    wait "$p2" || status=1
    wait "$p3" || status=1
    return "$status"
}

for ((attempt=0; attempt<60; attempt++)); do
    if [[ -s "$parts/prepare.time" ]]; then
        break
    fi
    sleep 2
done
if ! rg -q 'Exit status: 0' "$parts/prepare.time"; then
    exit 1
fi
run_group ids2017 ids2018 ids2018 ids2017 cic_unsw_nb15 ids2018 || exit 1
run_group ids2017 cic_unsw_nb15 ids2018 cic_unsw_nb15 cic_unsw_nb15 ids2017 || exit 1
"$app" scripts/run_crossdataset_windows_v2.py --parts "$parts" --collect || exit 1
OMP_NUM_THREADS=1 "$app" scripts/evaluate_crossdataset_windows_v2.py || exit 1
"$app" scripts/verify_crossdataset_v2.py || exit 1
date -Is > "$parts/finished"
