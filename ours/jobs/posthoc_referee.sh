#!/bin/bash
#SBATCH --job-name=posthoc_ref
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Post-hoc referee on saved bring-in results: how often did an explanation only hide a competitor?
# Usage: sbatch --export=ALL,FOLDER=results/matched_orig ours/jobs/posthoc_referee.sh
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source ~/venvs/trace/bin/activate
cd ~/TRACE
export PYTHONUNBUFFERED=1
python ours/analysis/posthoc_referee.py ${FOLDER:-results}
