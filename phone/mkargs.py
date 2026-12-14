#!/usr/bin/env python3
"""Write the phone's engine.args from its device profile and the model pack manifest.
usage: phone/mkargs.py devices/<id>.yaml [pack/manifest.json] > engine.args

What depends on the phone, and how it is chosen:
- hot experts kept in RAM (--nvq-hot): as many as fit after the fixed part of the pack and Android itself, down to 0.
  The fixed part is calibrated on the OnePlus Nord (MemTotal 11.62 GB -> 192 hot experts per layer, r9).
  The rest are read from flash when the router picks them, so fast storage hurts less when RAM is small.
- cores (--cpus): fastest cluster first, then the slow cluster; the two highest-numbered slow cores stay free for the
  phone's UI (on the Nord that is 7,6,0,1,2,3).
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
    prof = yaml_min(sys.argv[1])
    man = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), '..', 'pack', 'manifest.json')))
    if 'dotprod' not in prof.get('isa', ''):
        sys.exit(f"{prof.get('soc')} has no ARMv8.2 dot-product instructions; the engine's kernels need them (see AGENTS.md, older phones)")
    ram_gb = int(prof['ram_kb']) * 1024 / 1e9
    slot_gb = man['expert_bytes'] * man['layers'] / 1e9            # one more hot expert in every layer
    hot = int((ram_gb - man['fixed_gb']) / slot_gb) // 8 * 8
    hot = max(0, min(man['experts'], hot))
    # experts that don't fit stay on flash and are read when the router picks them, so small RAM costs speed, not quality
    if ram_gb < man['min_ram_gb']:
        sys.exit(f"{ram_gb:.1f} GB RAM: below the {man['min_ram_gb']} GB the dense part and Android need")

    cores = sorted(prof['cores'], key=lambda c: (-c[1], c[0]))
    slow = min(f for _, f in cores)
    fast = [c for c, f in cores if f > slow]
    little = sorted(c for c, f in cores if f == slow)
    if len(cores) >= 8: little = little[:-2]                       # leave two little cores to the UI
    cpus = ','.join(str(c) for c in fast + little)

    P = man['files']
    args = (f"--experts {P['experts']} --nvq-rank {P['rank']} --nvq-hot {hot} "
            f"--mtp {P['mtp']} --mtp-experts {P['mtp_experts']} --dense {','.join(P['dense'])} "
            f"--vocab {P['draft_vocab']} --cpus {cpus} --batch 16 --ctx 4096 --stop {man['stop_token']}")
    print(f"# written by phone/mkargs.py for {prof.get('id')} ({prof.get('model')}), pack {man['name']}")
    print(f"# {ram_gb:.1f} GB RAM -> {hot} of {man['experts']} experts per layer in RAM, the rest read from flash"
          f" ({prof.get('storage_read_mbs', '?')} MB/s); cores {cpus}")
    print(f"MODEL={P['trunk']}")
    print(f'ARGS="{args}"')
    print(f'SWEEP="{man["draft"]}"   # MTP chain up to 7 tokens, stop after a draft under p 0.9')
    print(f"ln -sf {man['engine']} nord")
    for k, v in man.get('env', {}).items():
        print(f"export {k}={v}")

main()
