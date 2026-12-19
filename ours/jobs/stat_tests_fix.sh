#!/bin/bash
#SBATCH --job-name=stat_fix
#SBATCH --partition=genoa
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out

module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source ~/venvs/trace/bin/activate
cd ~/TRACE
export TQDM_DISABLE=1
python run_stat_tests.py --task bring_in training.device=cpu evaluation.results_dir=results_fix
python run_stat_tests.py --task push_out training.device=cpu evaluation.results_dir=results_fix
