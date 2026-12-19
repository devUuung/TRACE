"""Run the LLM judge with an open model on a Snellius GPU.

Reads the prompts written by `judge.py build` and writes one answer per prompt in the
format `judge.py score` expects. Greedy decoding (no sampling), so a rerun gives the same answers.

  python ours/case_study/run_judge_llm.py --model ~/models/qwen2.5-14b-instruct \
      --requests case_study_out/judge_requests_v2.jsonl --out case_study_out/judge_responses_v2.jsonl

--dry_run skips the model and writes a fixed answer, to check the files without a GPU.
Needs: transformers, accelerate (and torch, already in the TRACE environment).
"""
import argparse, json, os, sys, time

SYSTEM = 'You are a careful, impartial evaluator. Answer with valid JSON only, exactly in the requested format.'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default=os.path.expanduser('~/models/qwen2.5-7b-instruct'),
                   help='local folder (or Hugging Face id) of an instruction-tuned model')
    p.add_argument('--requests', default='case_study_out/judge_requests_v2.jsonl')
    p.add_argument('--out', default='case_study_out/judge_responses_v2.jsonl')
    p.add_argument('--max_new_tokens', type=int, default=400)
    p.add_argument('--dry_run', action='store_true')
    a = p.parse_args()

    reqs = [json.loads(l) for l in open(a.requests)]
    done = set()
    if os.path.exists(a.out):  # resume: skip prompts that already have an answer
        done = {json.loads(l)['request_id'] for l in open(a.out) if l.strip()}
    todo = [r for r in reqs if r['request_id'] not in done]
    print(f'{len(reqs)} prompts, {len(done)} already answered, {len(todo)} to go')
    if not todo:
        return

    if a.dry_run:
        def answer(prompt):
            return '{"plausibility": {"A": [3], "B": [3]}, "relevance": "tie", "simplicity": "tie", "overall": "tie", "reason": "dry run"}'
    else:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            sys.exit('No GPU visible: run this inside a GPU job (see judge_llm.sh), or use --dry_run.')
        tok = AutoTokenizer.from_pretrained(a.model)
        # transformers 5 renamed torch_dtype to dtype
        kw = {'dtype': torch.bfloat16} if int(transformers.__version__.split('.')[0]) >= 5 else {'torch_dtype': torch.bfloat16}
        model = AutoModelForCausalLM.from_pretrained(a.model, device_map='cuda', **kw)
        model.eval()
        print(f'Loaded {a.model} on {torch.cuda.get_device_name(0)} (transformers {transformers.__version__})')

        def answer(prompt):
            msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt', return_dict=True)
            enc = {k: v.to('cuda') for k, v in enc.items()}
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            return tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()

    t0 = time.time()
    with open(a.out, 'a') as f:
        for k, r in enumerate(todo, 1):
            text = answer(r['prompt'])
            f.write(json.dumps(dict(request_id=r['request_id'], response=text), ensure_ascii=False) + '\n')
            f.flush()
            print(f'[{k}/{len(todo)}] {r["request_id"]}: {text[:90].replace(chr(10), " ")}')
    meta = dict(model=a.model, decoding='greedy', max_new_tokens=a.max_new_tokens, system_prompt=SYSTEM,
                prompts=len(reqs), seconds=round(time.time() - t0, 1), dry_run=a.dry_run)
    json.dump(meta, open(os.path.splitext(a.out)[0] + '_meta.json', 'w'), indent=2)
    print(f'Done in {meta["seconds"]} s. Answers: {a.out}')


if __name__ == '__main__':
    main()
