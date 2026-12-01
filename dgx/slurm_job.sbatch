#!/usr/bin/env bash
# Only if the DGX is managed by Slurm. Submit with:  sbatch dgx/slurm_job.sbatch
# Edit the resource lines to what the advisor allows.
#SBATCH --job-name=ids-train
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --output=logs/dgx/slurm_%j.log

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
# Activate the environment (edit to match how it was created).
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate ids

# Slurm sets CUDA_VISIBLE_DEVICES to the GPUs it granted; run_all.sh uses
# exactly those (one per job) and cuts CPU slices from the cores Slurm gave.
export IDS_DATA="${IDS_DATA:-/data/ids}"   # where dgx.extract_datasets put the data
bash dgx/run_all.sh dgx/jobs.txt
