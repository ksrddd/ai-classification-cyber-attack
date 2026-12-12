#!/usr/bin/env bash
set -eu
work=tmp/crossdataset-v3-followup
app=.venv-crossdataset/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
for model in lightgbm catboost; do
    jobs=()
    for seed in 42 43 44 45 46; do
        /usr/bin/time -v -o "$work/shap_${model}_$seed.time" "$app" scripts/run_shap_followup_v3.py --model "$model" --seed "$seed" > "$work/shap_${model}_$seed.log" 2>&1 &
        jobs+=("$!")
    done
    for job in "${jobs[@]}"; do wait "$job"; done
done
"$app" scripts/run_shap_followup_v3.py
date -Is > "$work/shap_ended"
