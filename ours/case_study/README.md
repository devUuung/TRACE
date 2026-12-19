# Case study: TRACE vs Greedy (ML-100K, bring-in, fix on)

Question: when TRACE and Greedy both explain the same recommendation, but differently,
which explanation is more plausible and more useful to a person?

Setting: SASRec on ML-100K, bring-in task (target at rank 2-50), loophole fix on, seeds 42-44.
Saved outputs (cards, labels, LLM answers, all scores) are in [`ours/results/case_study/`](../results/case_study).

## Files

| File | What it does |
|---|---|
| `case_study.py` | Reads the result files, matches users solved by both methods, selects 30 cases, writes blind case cards, computes four automatic plausibility checks |
| `plausibility_stats.py` | Confidence intervals for the automatic checks (paired bootstrap over users) |
| `judge.py` | `build`: LLM prompts (4 per case). `score`: TRACE vs Greedy per judge and agreement with the annotators |
| `run_judge_llm.py` | Runs an open LLM (greedy decoding) on the prompts; job script: `ours/jobs/judge_llm.sh` |
| `popularity_check.py` | Do the judges rate well-known movies as more plausible? |

All scripts are run from the repository root. Only `run_judge_llm.py` needs a GPU (and `transformers`);
`plausibility_stats.py` needs pandas and numpy; the others use the Python standard library.

## Step 1: build the cases

Greedy must save its edited history (`explainers/greedy_explainer.py` does this since our change), so the
Greedy runs come from `ours/jobs/greedy_matched.sh`, which writes to `results/matched_fix`.

```bash
python ours/case_study/case_study.py --results results/matched_fix --model sasrec --seed 42 43 44 --out case_study_out
```

Defaults: `--processed data/processed/ml-100k`, `--raw data/raw/ml-100k`, 15 near (target rank 2-10)
and 15 far (11-50) cases, `--sample_seed 0`.

| Output | For |
|---|---|
| `cards.md` | the case cards people read (methods hidden, A/B order random) |
| `cards.jsonl` | the same cards for the LLM |
| `annotation_items.csv` | plausibility of each inserted movie, 1-5 (to fill in) |
| `annotation_cases.csv` | relevance, simplicity, overall: A, B or tie (to fill in) |
| `key.csv` | which method is A and B. **Do not open before annotating.** |
| `plausibility_per_item.csv` | the four checks for every inserted movie of every matched user |
| `plausibility_summary.csv` | means per method, next to a random-movie baseline |
| `run_info.json` | how many users matched, how many identical / overlapping / different |

```bash
python ours/case_study/plausibility_stats.py case_study_out/plausibility_per_item.csv
```

## The plausibility definition and the four checks

> An edited history is plausible if it could realistically have come from this user: the inserted
> movies fit their taste, real users with similar histories also watch them, and they could have been
> watched at that time.

| Check | Computed as | Better |
|---|---|---|
| Taste fit | share of the user's own history that shares at least one genre with the inserted movie | higher |
| Co-occurrence lift | mean over the user's other movies h of P(inserted \| h) / P(inserted), counted over the other users | higher (1 = chance) |
| Time feasible | inserted movie released before the rating time of the movie it replaces | yes |
| Popularity gap | distance in percentile points between the inserted movie's popularity and the median popularity of the user's history | lower |

Every check is also computed for 30 random movies the user has not watched (`*_random` columns),
so each number can be read against chance. None of these uses the explained model.

## Step 2: manual annotation

Each annotator copies `annotation_items.csv` and `annotation_cases.csv` into
`case_study_out/humans/<name>/`, reads `cards.md` and fills them in alone (about an hour for 30 cases).
Plausibility anchors: 1 = clearly out of character, 3 = could go either way, 5 = fits perfectly.
In the saved outputs the three annotators (the authors) are anonymised as `annotator_1` to `annotator_3`;
`annotator_2` labelled 10 of the 30 cases.

## Step 3: LLM judge

```bash
python ours/case_study/judge.py build --cards case_study_out/cards.jsonl --out case_study_out/judge_requests_v2.jsonl
sbatch ours/jobs/judge_llm.sh                                                      # Qwen2.5-7B-Instruct
sbatch --export=ALL,MODEL=$HOME/models/qwen2.5-14b-instruct ours/jobs/judge_llm.sh  # Qwen2.5-14B-Instruct
```

Per case: one prompt per explanation (plausibility 1-5 per inserted movie, relevance 1-5, simplicity 1-5)
and the overall preference side by side in both orders; a verdict that flips with the order counts as a tie.
System prompt: "You are a careful, impartial evaluator. Answer with valid JSON only, exactly in the requested format."

## Step 4: score

```bash
python ours/case_study/judge.py score --dir case_study_out --humans case_study_out/humans \
    --responses case_study_out/judge_responses_v2_qwen2.5-14b-instruct.jsonl --tag qwen2.5-14b
python ours/case_study/popularity_check.py --dir case_study_out --humans case_study_out/humans \
    --responses case_study_out/judge_responses_v2_qwen2.5-14b-instruct.jsonl
```

`agreement_<tag>.csv`: Cohen's kappa between annotators and between the LLM and the human majority
(Spearman per movie for plausibility). `trace_vs_greedy_<tag>.csv`: cases won per criterion and mean
scores per method. `popularity_check.csv`: Spearman between plausibility scores and movie popularity.

## Results (saved in `ours/results/case_study/`)

| | TRACE | Greedy | Source |
|---|---|---|---|
| Automatic checks, 627 matched users: taste fit / co-occurrence lift / popularity gap | 0.41 / 2.14 / 26.8 | 0.36 / 2.00 / 44.2 | `plausibility_summary.csv`, CIs in `plausibility_stats.txt` |
| Explanations that insert the same movie twice | 0% | 17.5% | `plausibility_stats.txt` |
| Humans, majority overall (30 cases; 13 ties or splits) | 12 | 5 | `trace_vs_greedy_qwen2.5-14b.csv` |
| Humans, mean plausibility 1-5 | 2.59 | 2.35 | same |
| Qwen2.5-14B overall (7 order flips = tie) | 22 | 1 | same |
| Qwen2.5-14B mean plausibility 1-5 | 3.20 | 2.42 | same |
| Qwen2.5-7B overall | all 30 verdicts flipped with the order | | `trace_vs_greedy_qwen2.5-7b.csv` |

Agreement: 14B vs the human majority, kappa 0.23 / 0.35 / 0.34 (relevance / simplicity / overall), in the
range of the annotators among themselves (0.18-0.69); per-movie plausibility Spearman 0.29 (7B: 0.11).

Popularity: TRACE inserts more popular movies than Greedy (popularity percentile 64 vs 44 over all matched
users). The 14B judge rates popular movies as more plausible (Spearman 0.30, p = 0.004); the annotators on
average much less (0.11, p = 0.27). LLM-human agreement barely changes when popularity is held fixed
(0.29 -> 0.27). So part of the LLM's preference for TRACE may come from popularity.

## Caveats

- ML-100K timestamps are rating times, not viewing times; "watched N movies ago" follows rating order.
- Co-occurrence uses every user's full history, including the held-out last item.
- Random-movie baselines use 30 samples per edit (seeded), so they move slightly with `--sample_seed`.
- 30 cases and three annotators who are also the authors: the human results are indicative, not conclusive.
