"""Resumable self-distillation generator for Qwen4-35B-A3B drafter data.

Reads prompts/{test,train}.jsonl, renders each with the model's own chat template
(taken from the GGUF, default thinking = effort 'high'), tokenises with the
serving llama-server, and asks the server to continue from those exact token ids.
Writes one JSON line per completion to data/{split}-NNNNN.jsonl (1000 per shard).

Resume: on start, all existing shards are scanned and finished ids are skipped.
Stop:   touch /data/nord/drafter-data/STOP_GEN  (finishes in-flight requests, exits)
"""
import argparse, asyncio, glob, hashlib, json, os, sys, time

import httpx
from transformers.utils.chat_template_utils import _compile_jinja_template

ROOT = "/data/nord/mtp-tune"
SRC = "/data/nord/drafter-data"
TEMPLATE = open(f"{SRC}/chat_template.jinja").read()
TPL = _compile_jinja_template(TEMPLATE)
STOP_FILE = f"{ROOT}/STOP_NOTHINK"
EOS_ID = 248046  # <|im_end|> (tokenizer.ggml.eos_token_id)
MAX_PROMPT = 1100
MAX_NEW = 768
SHARD = 1000


def render(messages, pid=""):
    # thinking OFF. Half rendered like the bench prompts (no system line, "<think>\n\n</think>\n\n"),
    # half with the template's own off form ("Reasoning effort is set to off." + "<think></think>").
    t = TPL.render(messages=messages, add_generation_prompt=True, tools=None, enable_thinking=False)
    if int(hashlib.sha1(pid.encode()).hexdigest()[8:12], 16) % 2 == 0:
        t = t.replace("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n", "", 1)
        assert t.endswith("<think></think>")
        t = t[: -len("<think></think>")] + "<think>\n\n</think>\n\n"
    return t


def sampling_for(pid, temp_frac):
    h = int(hashlib.sha1(pid.encode()).hexdigest()[:8], 16)
    if (h % 1000) < temp_frac * 1000:
        return {"mode": "sample", "temperature": 0.7, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
                "seed": h % (2**31)}
    return {"mode": "greedy", "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "seed": 0}


class Writer:
    def __init__(self, split):
        self.split = split
        self.files = sorted(glob.glob(f"{ROOT}/data-nothink/{split}-*.jsonl"))
        self.count = 0
        self.done = set()
        for f in self.files:
            with open(f) as fh:
                for line in fh:
                    try:
                        self.done.add(json.loads(line)["id"])
                        self.count += 1
                    except Exception:
                        pass  # torn last line from a kill; ignored
        self.fh = None
        self.cur = None

    def write(self, rec):
        idx = self.count // SHARD
        if idx != self.cur:
            if self.fh:
                self.fh.close()
            self.fh = open(f"{ROOT}/data-nothink/{self.split}-{idx:05d}.jsonl", "a")
            self.cur = idx
        self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.fh.flush()
        self.count += 1
        self.done.add(rec["id"])


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--train-target", type=int, default=20000)
    ap.add_argument("--temp-frac", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="debug: stop after N new completions")
    a = ap.parse_args()
    os.makedirs(f"{ROOT}/data-nothink", exist_ok=True)

    writers = {s: Writer(s) for s in ("test", "train")}  # test stays empty
    queue = []
    for split in ("train",):
        w = writers[split]
        need = a.train_target - w.count
        for ln, line in enumerate(open(f"{SRC}/prompts/{split}.jsonl")):
            if ln < 25000:
                continue
            if need <= 0:
                break
            p = json.loads(line)
            if p["id"] in w.done:
                continue
            queue.append((split, p))
            need -= 1
    total_new = len(queue)
    print(f"[start] test done={writers['test'].count} train done={writers['train'].count} "
          f"queued={total_new}", flush=True)
    if a.limit:
        queue = queue[: a.limit]

    stats = {"n": 0, "gen": 0, "prompt": 0, "skipped": 0, "t0": time.time(), "err": 0}
    qi = iter(queue)
    lock = asyncio.Lock()
    client = httpx.AsyncClient(base_url=a.url, timeout=httpx.Timeout(900.0))

    async def worker():
        while not os.path.exists(STOP_FILE):
            async with lock:
                item = next(qi, None)
            if item is None:
                return
            split, p = item
            for attempt in range(5):
                try:
                    text = render(p["messages"], p["id"])
                    r = await client.post("/tokenize", json={"content": text, "add_special": False,
                                                              "parse_special": True})
                    ids = r.json()["tokens"]
                    if len(ids) > MAX_PROMPT:
                        stats["skipped"] += 1
                        break
                    sp = sampling_for(p["id"], a.temp_frac)
                    body = {"prompt": ids, "n_predict": MAX_NEW, "temperature": sp["temperature"],
                            "top_k": sp["top_k"], "top_p": sp["top_p"], "min_p": sp["min_p"],
                            "seed": sp["seed"], "repeat_penalty": 1.0, "presence_penalty": 0.0,
                            "frequency_penalty": 0.0, "dry_multiplier": 0.0, "xtc_probability": 0.0,
                            "typical_p": 1.0, "return_tokens": True, "cache_prompt": False,
                            "stream": False}
                    r = await client.post("/completion", json=body)
                    r.raise_for_status()
                    out = r.json()
                    comp = list(out["tokens"])
                    stop_eos = out.get("stop_type") == "eos"
                    if stop_eos:
                        comp.append(EOS_ID)
                    rec = {"id": p["id"], "split": split, "task": p["task"], "source": p["source"],
                           "messages": p["messages"], "prompt_text": text, "prompt_ids": ids,
                           "completion_ids": comp, "completion_text": out["content"],
                           "finish": "eos" if stop_eos else ("length" if out.get("stop_type") == "limit"
                                                             else out.get("stop_type")),
                           "sampling": {**sp, "max_new_tokens": MAX_NEW},
                           "thinking": "off",
                           "model": "Qwen4-35B-A3B-Q8_0.gguf"}
                    async with lock:
                        writers[split].write(rec)
                    stats["n"] += 1
                    stats["gen"] += len(comp)
                    stats["prompt"] += len(ids)
                    break
                except Exception as e:
                    stats["err"] += 1
                    print(f"[err] {p['id']} attempt {attempt}: {type(e).__name__} {str(e)[:200]}", flush=True)
                    # server restarting/down: wait until healthy again instead of burning attempts
                    while not os.path.exists(STOP_FILE):
                        try:
                            if (await client.get("/health")).status_code == 200:
                                break
                        except Exception:
                            pass
                        await asyncio.sleep(15)
                    await asyncio.sleep(2 * (attempt + 1))

    async def reporter():
        while True:
            await asyncio.sleep(60)
            dt = time.time() - stats["t0"]
            rate = stats["gen"] / dt
            left = total_new - stats["n"] - stats["skipped"]
            per = stats["gen"] / max(stats["n"], 1)
            eta_h = left * per / max(rate, 1e-9) / 3600
            print(f"[{time.strftime('%H:%M:%S')}] done={stats['n']} (+test {writers['test'].count} / "
                  f"train {writers['train'].count}) gen_tok={stats['gen']} gen_tok/s={rate:.1f} "
                  f"avg_len={per:.0f} skipped={stats['skipped']} err={stats['err']} "
                  f"left={left} eta={eta_h:.1f}h", flush=True)

    rep = asyncio.create_task(reporter())
    await asyncio.gather(*[worker() for _ in range(a.workers)])
    rep.cancel()
    dt = time.time() - stats["t0"]
    print(f"[end] new={stats['n']} gen_tok={stats['gen']} in {dt:.0f}s "
          f"({stats['gen']/max(dt,1):.1f} tok/s) stop_file={os.path.exists(STOP_FILE)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
