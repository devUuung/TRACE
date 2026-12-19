#!/bin/bash
#SBATCH --job-name=fixtest
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:30:00
#SBATCH --output=results/fixtest/logs/fixtest_%j.out

module load 2024
module load Python/3.12.3-GCCcore-13.3.0
source ~/venvs/trace/bin/activate
cd ~/TRACE
export PYTHONUNBUFFERED=1

# same settings as E1, but only SASRec, 50 users, seed 42
COMMON="model.name=sasrec data.dataset=ml-100k targeted.enabled=true explainer.max_edits=5 explainer.query_budget=10000 evaluation.n_users=50 evaluation.n_seeds=1 seed=42 evaluation.results_dir=results/fixtest"
TRACE_SETTINGS="beam.beam_width=5 beam.k_context=6 beam.k_target_nn=3 beam.k_local_nn=3 beam.candidate_strategy=pacer_lite beam.position_strategy=influence beam.position_top_m=5 beam.pacer_shortlist_size=12"
BRING_IN="targeted.constraint=bring_in targeted.rank_min=2 targeted.rank_max=50"
PUSH_OUT="targeted.constraint=push_out targeted.rank_min=1 targeted.rank_max=1 targeted.top_k=50"

for FIX in false true; do
  for TASK in "$BRING_IN" "$PUSH_OUT"; do
    python run_explain.py $COMMON $TASK explainer.name=beam $TRACE_SETTINGS explainer.forbid_constraint_items=$FIX evaluation.run_tag=fix$FIX
    python run_explain.py $COMMON $TASK explainer.name=ga     explainer.forbid_constraint_items=$FIX evaluation.run_tag=fix$FIX
    python run_explain.py $COMMON $TASK explainer.name=greedy explainer.forbid_constraint_items=$FIX evaluation.run_tag=fix$FIX
  done
done
