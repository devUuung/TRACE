#!/bin/bash
#SBATCH --job-name=judge_llm
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# LLM judge for the case study: 60 prompts, one open model, greedy decoding.
# Submit from ~/TRACE:  sbatch ours/jobs/judge_llm.sh
# Another model:        sbatch --export=ALL,MODEL=$HOME/models/qwen2.5-14b-instruct case-study/judge_llm.sh
# Answers go to case_study_out/judge_responses_v2_<model folder name>.jsonl

module purge
module load 2023 Python/3.11.3-GCCcore-12.3.0
source ~/venvs/trace/bin/activate
cd ~/TRACE
export HF_HUB_OFFLINE=1   # the model was downloaded on the login node
MODEL=${MODEL:-$HOME/models/qwen2.5-7b-instruct}
REQ=${REQ:-case_study_out/judge_requests_v2.jsonl}
OUT=${OUT:-case_study_out/judge_responses_v2_$(basename "$MODEL").jsonl}

python ours/case_study/run_judge_llm.py --model "$MODEL" --requests "$REQ" --out "$OUT"
