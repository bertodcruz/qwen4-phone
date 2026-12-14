#!/usr/bin/env python3
"""Fetch public benchmark sets from the HF hub and write fixed subsets (seed 1234) to bench/data/*.jsonl."""
import json, random, os
from datasets import load_dataset
SEED = 1234
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
def dump(name, rows):
    with open(f'{D}/{name}.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    print(name, len(rows))
he = load_dataset('openai/openai_humaneval', split='test')
dump('humaneval', [dict(id=r['task_id'], prompt=r['prompt'], test=r['test'], entry_point=r['entry_point']) for r in he])
mb = load_dataset('google-research-datasets/mbpp', 'sanitized', split='test')   # 257 problems, all used
dump('mbpp', [dict(id=r['task_id'], text=r['prompt'], tests=r['test_list'], imports=r['test_imports']) for r in mb])
gs = list(load_dataset('openai/gsm8k', 'main', split='test'))
random.Random(SEED).shuffle(gs)
dump('gsm8k', [dict(id=i, question=r['question'], answer=r['answer'].split('####')[-1].strip().replace(',', '')) for i, r in enumerate(gs[:500])])
mm = load_dataset('cais/mmlu', 'all', split='test')
by = {}
for i, r in enumerate(mm): by.setdefault(r['subject'], []).append((i, r))
rng = random.Random(SEED); rows = []
tot = len(mm)
for s in sorted(by):   # stratified: each subject gets its share of 1000 (at least 5)
    k = max(5, round(1000 * len(by[s]) / tot)); pick = rng.sample(by[s], min(k, len(by[s])))
    rows += [dict(id=i, subject=s, question=r['question'], choices=r['choices'], answer='ABCD'[r['answer']]) for i, r in pick]
dump('mmlu', rows)
ife = load_dataset('google/IFEval', split='train')
dump('ifeval', [dict(id=r['key'], prompt=r['prompt'], instruction_id_list=r['instruction_id_list'], kwargs=r['kwargs']) for r in ife])
