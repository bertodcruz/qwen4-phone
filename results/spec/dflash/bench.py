"""Greedy acceptance bench against a running llama-server.
usage: bench.py PORT LABEL N_PREDICT [n_max ...]
For each prompt: POST /completion with temperature 0 (top_k 1), read timings.draft_n / draft_n_accepted.
Accepted length per verify pass (AL) = tokens generated after the first / verify passes,
passes = (predicted_n - 1) - draft_n_accepted   (each pass emits accepted + 1 tokens).
"""
import json, sys, time, urllib.request
port, label, n_pred = sys.argv[1], sys.argv[2], int(sys.argv[3])
nmaxes = [int(x) for x in sys.argv[4:]] or [None]
import os
prompts = json.load(open(os.environ.get("PROMPTS", "/data/nord/spec/dflash/prompts.json")))
res_path = f"/data/nord/spec/dflash/results-{label}.jsonl"
done = {}
try:
    for line in open(res_path):
        d = json.loads(line)
        if not d.get("summary"):
            done[(d["n_max"], d["name"])] = d
except FileNotFoundError:
    pass
out = open(res_path, "a")

def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))

for nmax in nmaxes:
    agg = {}
    for p in prompts:
        if (nmax, p["name"]) in done:  # resume: reuse finished rows
            d = done[(nmax, p["name"])]
            a = agg.setdefault(p["task"], [0, 0]); a[0] += d["predicted_n"] - 1; a[1] += d["passes"]
            continue
        body = {"prompt": p["prompt"], "n_predict": n_pred, "temperature": 0.0, "top_k": 1, "seed": 1,
                "cache_prompt": False, "ignore_eos": False}
        if nmax is not None:
            body["speculative.n_max"] = nmax
            body["speculative.n_min"] = 0
        t0 = time.time()
        r = post(body)
        tm = r.get("timings", {})
        n = tm.get("predicted_n", 0)
        dn = tm.get("draft_n", 0)
        da = tm.get("draft_n_accepted", 0)
        passes = max(1, (n - 1) - da)
        al = (n - 1) / passes
        rec = {"label": label, "n_max": nmax, "task": p["task"], "name": p["name"], "predicted_n": n,
               "draft_n": dn, "accepted": da, "passes": passes, "AL": round(al, 3),
               "tok_s": round(tm.get("predicted_per_second", 0), 1), "wall": round(time.time() - t0, 1),
               "text_head": r.get("content", "")[:80]}
        out.write(json.dumps(rec) + "\n"); out.flush()
        a = agg.setdefault(p["task"], [0, 0]); a[0] += n - 1; a[1] += passes
        print(json.dumps(rec), flush=True)
    tot = [sum(v[0] for v in agg.values()), sum(v[1] for v in agg.values())]
    summary = {"label": label, "n_max": nmax, "block": (nmax + 1) if nmax else None,
               "AL_by_task": {k: round(v[0] / v[1], 3) for k, v in agg.items()},
               "AL_all": round(tot[0] / tot[1], 3), "summary": True}
    out.write(json.dumps(summary) + "\n"); out.flush()
    print(json.dumps(summary), flush=True)
