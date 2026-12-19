#!/bin/bash
#SBATCH --job-name=e1_ml100k
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --output=results/e1/logs/ml100k_%A_%a.out

module load 2024
module load Python/3.12.3-GCCcore-13.3.0
source ~/venvs/trace/bin/activate
cd ~/TRACE

MODELS=(sasrec bert4rec gru4rec)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

COMMON="model.name=$MODEL data.dataset=ml-100k explainer.max_edits=5 explainer.query_budget=10000 \
  evaluation.n_users=500 evaluation.n_seeds=1 seed=${SEED:-42} evaluation.results_dir=results/e1"
BRING_IN="targeted.enabled=true targeted.constraint=bring_in targeted.rank_min=2 targeted.rank_max=50"
PUSH_OUT="targeted.enabled=true targeted.constraint=push_out targeted.rank_min=1 targeted.rank_max=1 targeted.top_k=50"
TRACE="explainer.name=beam beam.beam_width=5 beam.k_context=6 beam.k_target_nn=3 beam.k_local_nn=3 \
  beam.candidate_strategy=pacer_lite beam.position_strategy=influence beam.position_top_m=5 beam.pacer_shortlist_size=12"

for TASKNAME in bring_in push_out; do
  if [ "$TASKNAME" = bring_in ]; then TASK=$BRING_IN; else TASK=$PUSH_OUT; fi
  echo "===== $MODEL | TRACE | $TASKNAME ====="
  python run_explain.py $COMMON $TASK $TRACE
  for METHOD in ga greedy; do
    echo "===== $MODEL | $METHOD | $TASKNAME ====="
    python run_explain.py $COMMON $TASK explainer.name=$METHOD
  done
done
