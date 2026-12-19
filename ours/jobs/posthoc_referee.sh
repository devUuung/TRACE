#!/bin/bash
#SBATCH --job-name=posthoc_ref
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:30:00
#SBATCH --output=posthoc_referee_%j.out

module load 2024
module load Python/3.12.3-GCCcore-13.3.0
source ~/venvs/trace/bin/activate
cd ~/TRACE
export PYTHONUNBUFFERED=1
python ours/analysis/posthoc_referee.py ${FOLDER:-results}
