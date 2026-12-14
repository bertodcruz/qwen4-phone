#!/usr/bin/env python3
"""Write the phone's engine.args from its device profile and the model pack manifest.
usage: phone/mkargs.py devices/<id>.yaml [pack/manifest.json] [--ctx N] > engine.args

What depends on the phone, and how it is chosen:
- RAM left after the fixed part of the pack and Android (fixed_gb, measured on the OnePlus Nord) is split between hot
  experts and context:
  - hot experts kept in RAM (--nvq-hot): up to hot_target per layer (192, what the Nord's ~12 tok/s on code needs).
    The rest are read from flash when the router picks them, so fewer hot experts cost speed, not quality.
  - context (--ctx, CTX): every byte left after the hot experts, at ctx_bytes_per_token, up to the model's ctx_max
    (Qwen4: 1M tokens), at least ctx_min. A full conversation touches all of it, so it is budgeted in full.
  --ctx N picks the context instead and gives the hot experts what is left: a longer context costs speed, a shorter
  one buys it back.
- cores (--cpus): fastest cluster first, then the slow cluster; the two highest-numbered slow cores stay free for the
  phone's UI (on the Nord that is 7,6,0,1,2,3) and join only the prompt prefill (NORD_PREFILL_CPUS, 4,5 on the Nord).
"""
import json, os, re, sys

def yaml_min(path):   # the profile is flat key: value plus a 'cores' list; no yaml dependency
    d, cores = {}, []
    for line in open(path):
        line = line.split('#', 1)[0].rstrip()
        m = re.match(r'\s+- \[(\d+),\s*(\d+)\]', line)
        if m: cores.append((int(m.group(1)), int(m.group(2)))); continue
        m = re.match(r'([a-z_]+):\s*(.*)$', line)
        if m: d[m.group(1)] = m.group(2).strip()
    d['cores'] = cores
    return d

def main():
    argv, ctx = sys.argv[1:], None
    if '--ctx' in argv:
        i = argv.index('--ctx'); ctx = int(argv[i + 1]); del argv[i:i + 2]
    prof = yaml_min(argv[0])
    man = json.load(open(argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'pack', 'manifest.json')))
    if 'dotprod' not in prof.get('isa', ''):
        sys.exit(f"{prof.get('soc')} has no ARMv8.2 dot-product instructions; the engine's kernels need them (see AGENTS.md, older phones)")
    ram_gb = int(prof['ram_kb']) * 1024 / 1e9
    slot_gb = man['expert_bytes'] * man['layers'] / 1e9            # one more hot expert in every layer
    bpt = man['ctx_bytes_per_token'] / 1e9                          # GB per token of context
    cmin, cmax = man['ctx_min'], man['ctx_max']
    budget = ram_gb - man['fixed_gb']                               # for hot experts + context
    if ctx is None:                                                 # hot experts for the target speed, the rest to context
        hot = min(man['hot_target'], man['experts'], int((budget - cmin * bpt) / slot_gb) // 8 * 8)
        hot = max(0, hot)
        ctx = min(cmax, int((budget - hot * slot_gb) / bpt) // 1024 * 1024)
    else:                                                           # context as asked, hot experts get the rest
        if not cmin <= ctx <= cmax:
            sys.exit(f"--ctx {ctx}: pick {cmin} to {cmax} tokens")
        hot = max(0, min(man['experts'], int((budget - ctx * bpt) / slot_gb) // 8 * 8))
    ctx = max(cmin, ctx)
    ctx_gb = ctx * bpt
    # experts that don't fit stay on flash and are read when the router picks them, so small RAM costs speed, not quality
    if ram_gb < man['min_ram_gb']:
        sys.exit(f"{ram_gb:.1f} GB RAM: below the {man['min_ram_gb']} GB the dense part and Android need")

    cores = sorted(prof['cores'], key=lambda c: (-c[1], c[0]))
    slow = min(f for _, f in cores)
    fast = [c for c, f in cores if f > slow]
    little = sorted(c for c, f in cores if f == slow)
    ui = little[-2:] if len(cores) >= 8 else []
    if ui: little = little[:-2]                                     # leave two little cores to the UI while it decodes
    cpus = ','.join(str(c) for c in fast + little)

    P = man['files']
    args = (f"--experts {P['experts']} --nvq-rank {P['rank']} --nvq-hot {hot} "
            f"--mtp {P['mtp']} --mtp-experts {P['mtp_experts']} --dense {','.join(P['dense'])} "
            f"--vocab {P['draft_vocab']} --cpus {cpus} --batch 64 --ctx {ctx} --stop {man['stop_token']}")
    print(f"# written by phone/mkargs.py for {prof.get('id')} ({prof.get('model')}), pack {man['name']}")
    print(f"# {ram_gb:.1f} GB RAM -> {hot} of {man['experts']} experts per layer in RAM, the rest read from flash"
          f" ({prof.get('storage_read_mbs', '?')} MB/s); cores {cpus}")
    print(f"# context {ctx} tokens ({ctx_gb:.2f} GB at full length); phone/mkargs.py --ctx N trades hot experts for context")
    print(f"CTX={ctx}")
    print(f"MODEL={P['trunk']}")
    print(f'ARGS="{args}"')
    print(f'SWEEP="{man["draft"]}"   # drafting K:mtp_chain:ngram_min:pskip:pth (manifest draft)')
    print(f"ln -sf {man['engine']} nord")
    for k, v in man.get('env', {}).items():
        print(f"export {k}={v}")
    if ui:   # the UI's two little cores join the prompt prefill only (the UI is idle while a prompt is read)
        print(f"export NORD_PREFILL_CPUS={','.join(map(str, ui))}")
    print("export NORD_CACHE_LIVE=1   # reuse the previous reply's state when the next request extends it")

main()
