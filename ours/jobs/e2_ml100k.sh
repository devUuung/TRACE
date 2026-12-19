#!/bin/bash
#SBATCH --job-name=e2_ml100k
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --output=results/e2/logs/ml100k_%A_%a.out

module load 2024
module load Python/3.12.3-GCCcore-13.3.0
source ~/venvs/trace/bin/activate
cd ~/TRACE
export PYTHONUNBUFFERED=1

MODELS=(sasrec bert4rec gru4rec)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
SEED=${SEED:-42}

COMMON="model.name=$MODEL data.dataset=ml-100k targeted.enabled=true explainer.max_edits=5 explainer.query_budget=10000 evaluation.n_users=500 evaluation.n_seeds=1 seed=$SEED evaluation.results_dir=results/e2"
TRACE_SETTINGS="beam.beam_width=5 beam.k_context=6 beam.k_target_nn=3 beam.k_local_nn=3 beam.candidate_strategy=pacer_lite beam.position_strategy=influence beam.position_top_m=5 beam.pacer_shortlist_size=12"
BRING_IN="targeted.constraint=bring_in targeted.rank_min=2 targeted.rank_max=50"
PUSH_OUT="targeted.constraint=push_out targeted.rank_min=1 targeted.rank_max=1 targeted.top_k=50"
FIX="explainer.forbid_constraint_items=true evaluation.run_tag=fixtrue"

# all methods, both tasks, with the loophole fix on
for TASK in "$BRING_IN" "$PUSH_OUT"; do
  python run_explain.py $COMMON $TASK explainer.name=beam $TRACE_SETTINGS $FIX
  python run_explain.py $COMMON $TASK explainer.name=ga     $FIX
  python run_explain.py $COMMON $TASK explainer.name=greedy $FIX
done
# original code, TRACE bring-in only: measures how often TRACE hides a competitor
python run_explain.py $COMMON $BRING_IN explainer.name=beam $TRACE_SETTINGS evaluation.run_tag=fixfalse
