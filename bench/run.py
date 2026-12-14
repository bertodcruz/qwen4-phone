#!/usr/bin/env python3
"""Benchmark harness: drive a llama-server over its OpenAI chat endpoint, greedy, thinking off, and score.
usage: run.py NAME [--port 8291] [--tasks humaneval,mbpp,gsm8k,mmlu] [--conc 8]
Writes bench/results/NAME/TASK.jsonl (one line per question, resumable) and prints a score per task.
Code runs in a bubblewrap sandbox (no network, read-only /usr, tmpfs /tmp, 15 s timeout, 2 GB address space)."""
import json, os, re, sys, subprocess, tempfile, argparse, threading
from concurrent.futures import ThreadPoolExecutor
import urllib.request, urllib.error, time

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('name'); ap.add_argument('--port', type=int, default=8291)
ap.add_argument('--rescore', action='store_true', help='re-score saved outputs, no generation')
ap.add_argument('--tasks', default='humaneval,mbpp,gsm8k,mmlu'); ap.add_argument('--conc', type=int, default=8)
A = ap.parse_args()
OUT = f'{HERE}/results/{A.name}'; os.makedirs(OUT, exist_ok=True)
URL = f'http://127.0.0.1:{A.port}/v1/chat/completions'

def chat(user, max_tokens):
    body = dict(messages=[{'role': 'user', 'content': user}], temperature=0, top_k=1, seed=1234, max_tokens=max_tokens,
                chat_template_kwargs={'enable_thinking': False})
    req = urllib.request.Request(URL, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    for k in range(30):   # retry while the server is (re)loading
        try:
            r = json.load(urllib.request.urlopen(req, timeout=1800)); break
        except (urllib.error.URLError, ConnectionError):
            if k == 29: raise
            time.sleep(20)
    c = r['choices'][0]
    return c['message'].get('content') or '', c.get('finish_reason'), r.get('usage', {}).get('completion_tokens')

def load(t): return [json.loads(l) for l in open(f'{HERE}/data/{t}.jsonl')]

def code_block(s):
    bl = re.findall(r'```(?:python|py|Python)?\s*\n(.*?)```', s, re.S)
    if bl: return max(bl, key=len)
    m = re.search(r'```(?:python|py)?\s*\n(.*)', s, re.S)   # unterminated block (hit max_tokens)
    return m.group(1) if m else s

def sandbox(prog, timeout=15):
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f: f.write(prog); p = f.name
    try:
        r = subprocess.run(['prlimit', '--as=2000000000', '--', 'bwrap', '--unshare-all', '--die-with-parent', '--new-session',
                            '--ro-bind', '/usr', '/usr', '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
                            '--symlink', 'usr/bin', '/bin', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
                            '--ro-bind', p, '/tmp/prog.py', '--chdir', '/tmp', '/usr/bin/python3', '/tmp/prog.py'],
                           capture_output=True, timeout=timeout, text=True)
        return r.returncode == 0, (r.stderr or '')[-400:]
    except subprocess.TimeoutExpired:
        return False, 'timeout'
    finally:
        os.unlink(p)

# ---- tasks: (prompt, max_tokens, scorer(row, reply) -> dict with 'ok')
def he_prompt(r):
    return ('Complete the following Python function. Reply with the complete function (including the signature and any '
            'imports it needs) in a single ```python code block.\n\n```python\n' + r['prompt'] + '```'), 1024
def he_score(r, out):
    code = code_block(out)
    hdr = '\n'.join(l for l in r['prompt'].splitlines() if l.startswith(('import ', 'from ')))
    # the prompt (imports, helpers, signature + docstring = a valid stub) always goes first; a full definition in the reply overrides the stub
    body = (r['prompt'] + '\n\n' + code) if re.search(rf'def\s+{re.escape(r["entry_point"])}\s*\(', code) else (r['prompt'] + code)
    ok, err = sandbox(body + '\n\n' + r['test'] + f'\n\ncheck({r["entry_point"]})\n')
    return dict(ok=ok, err=err)

def mbpp_prompt(r):
    return ('You are an expert Python programmer, and here is your task: ' + r['text'] +
            ' Your code should pass these tests:\n\n' + '\n'.join(r['tests']) +
            '\n\nReply with the code in a single ```python code block.'), 1024
def mbpp_score(r, out):
    prog = '\n'.join(r['imports']) + '\n' + code_block(out) + '\n\n' + '\n'.join(r['tests']) + '\n'
    ok, err = sandbox(prog)
    return dict(ok=ok, err=err)

def gsm_prompt(r):
    return ('Solve the following math problem step by step. At the end, write the final answer on its own line as '
            '"The answer is N." where N is a number.\n\n' + r['question']), 1024
NUM = r'-?\$?\d[\d,]*(?:\.\d+)?'
def norm(x):
    x = x.replace('$', '').replace(',', '').rstrip('.')
    try: v = float(x); return str(int(v)) if v == int(v) else str(v)
    except ValueError: return x
def gsm_score(r, out):
    m = re.findall(r'answer is[:\s]*\**\s*(' + NUM + ')', out, re.I)
    pred = m[-1] if m else (re.findall(NUM, out) or [''])[-1]
    pred = norm(pred)
    return dict(ok=pred == norm(r['answer']), pred=pred, gold=r['answer'])

def mmlu_prompt(r):   # zero-shot CoT, simple-evals style: reason, then a last line "Answer: X"
    s = r['subject'].replace('_', ' ')
    ch = '\n'.join(f'{L}) {c}' for L, c in zip('ABCD', r['choices']))
    return (f'Answer the following multiple choice question about {s}. The last line of your response should be of the '
            f'form "Answer: $LETTER" (without quotes) where LETTER is one of ABCD. Think step by step before answering.'
            f'\n\n{r["question"]}\n\n{ch}'), 1024
def mmlu_score(r, out):
    m = re.findall(r'Answer\s*:\s*[\*\$\\{(\s]*(?:text\{|textbf\{|boxed\{)?\s*\(?([ABCD])\b', out)
    pred = m[-1] if m else ''
    return dict(ok=pred == r['answer'], pred=pred, gold=r['answer'])

def ife_prompt(r): return r['prompt'], 1536
def ife_score(r, out): return dict(ok=False)   # scored by score_ifeval.py

TASKS = dict(ifeval=(ife_prompt, ife_score), humaneval=(he_prompt, he_score), mbpp=(mbpp_prompt, mbpp_score), gsm8k=(gsm_prompt, gsm_score), mmlu=(mmlu_prompt, mmlu_score))

for t in A.tasks.split(','):
    rows = load(t); pf, sf = TASKS[t]; path = f'{OUT}/{t}.jsonl'
    done = {}
    if os.path.exists(path):
        for l in open(path): d = json.loads(l); done[d['id']] = d
    lock = threading.Lock(); fo = open(path, 'a')
    def one(r):
        if r['id'] in done:
            if not A.rescore: return done[r['id']]
            o = done[r['id']]; o.update(sf(r, o['output'])); return o
        p, mt = pf(r); out, fin, ntok = chat(p, mt)
        d = dict(id=r['id'], prompt=p, output=out, finish=fin, tokens=ntok, **sf(r, out))
        with lock: fo.write(json.dumps(d) + '\n'); fo.flush()
        return d
    with ThreadPoolExecutor(A.conc) as ex: res = list(ex.map(one, rows))
    fo.close()
    if A.rescore:
        with open(path, 'w') as f:
            for d in res: f.write(json.dumps(d) + '\n')
    if t == 'ifeval': print(f'{A.name} ifeval: {len(res)} outputs (score with score_ifeval.py)', flush=True); continue
    n = len(res); k = sum(d['ok'] for d in res)
    print(f'{A.name} {t}: {k}/{n} = {100 * k / n:.2f}%', flush=True)
    with open(f'{OUT}/summary.tsv', 'a') as f: f.write(f'{t}\t{k}\t{n}\t{100 * k / n:.2f}\n')
