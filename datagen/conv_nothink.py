# data-nothink jsonl -> shards-nothink2/sNNNNN/meta.json (train-only rows for GenSeqs; skips ids already in shards/)
import json, glob, os
B = '/data/nord/mtp-tune'
have = {m['id'] for d in glob.glob(f'{B}/shards/s*/meta.json') for m in json.load(open(d))}
rows, seen = [], set()
for f in sorted(glob.glob(f'{B}/data-nothink/train-*.jsonl')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r['id'] in have or r['id'] in seen: continue
        seen.add(r['id'])
        t = r['prompt_ids'] + r['completion_ids']
        rows.append(dict(key='nothink2:' + r['id'], id=r['id'], src='nothink2', task=r['task'],
                         plen=len(r['prompt_ids']), n=len(t), tokens=t))
out = f'{B}/shards-nothink2'
os.makedirs(out, exist_ok=True)
for p in glob.glob(f'{out}/s*/meta.json'): os.remove(p)
for i in range(0, len(rows), 64):
    d = f'{out}/s{i // 64:05d}'; os.makedirs(d, exist_ok=True)
    json.dump(rows[i:i + 64], open(f'{d}/meta.json', 'w'))
print('rows', len(rows), 'tokens', sum(r['n'] - r['plen'] for r in rows))
