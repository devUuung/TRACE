#!/bin/bash
#SBATCH --job-name=posthoc_ref
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=posthoc_referee_%j.out
module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source ~/venvs/trace/bin/activate
cd ~/TRACE
python ours/posthoc_referee.py ${FOLDER:-results}
