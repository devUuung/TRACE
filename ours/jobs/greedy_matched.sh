#!/bin/bash
#SBATCH --job-name=greedy_matched
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --output=results/matched_logs/greedy_%A_%a.out

module load 2024
module load Python/3.12.3-GCCcore-13.3.0
source ~/venvs/trace/bin/activate
cd ~/TRACE
export PYTHONUNBUFFERED=1

MODELS=(sasrec bert4rec gru4rec)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
SEED=${SEED:-42}

COMMON="model.name=$MODEL data.dataset=ml-100k explainer.name=greedy targeted.enabled=true explainer.max_edits=5 explainer.query_budget=10000 evaluation.n_users=500 evaluation.n_seeds=1 seed=$SEED"
BRING_IN="targeted.constraint=bring_in targeted.rank_min=2 targeted.rank_max=50"
PUSH_OUT="targeted.constraint=push_out targeted.rank_min=1 targeted.rank_max=1 targeted.top_k=50"

for TASK in "$BRING_IN" "$PUSH_OUT"; do
  # original code (fix off) and fixed code (fix on), each into its own folder, no run tag
  python run_explain.py $COMMON $TASK explainer.forbid_constraint_items=false evaluation.results_dir=results/matched_orig
  python run_explain.py $COMMON $TASK explainer.forbid_constraint_items=true  evaluation.results_dir=results/matched_fix
done
