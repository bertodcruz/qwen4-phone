import json
P = lambda u: "<|im_start|>user\n" + u + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
r = lambda f: open(f).read()
prompts = []
prompts.append(("code", "code_inventory_dataclass", r("/data/nord/spec/p1.txt")))
prompts.append(("code", "code_js_to_ts", P("""Convert this JavaScript module to TypeScript with strict types. Return the whole file.

```js
const DEFAULT_TIMEOUT = 5000;

export async function fetchJson(url, opts = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), opts.timeout || DEFAULT_TIMEOUT);
  try {
    const res = await fetch(url, { ...opts, signal: controller.signal });
    if (!res.ok) {
      throw new Error(`Request failed: ${res.status} ${res.statusText}`);
    }
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

export function groupBy(list, keyFn) {
  const out = {};
  for (const item of list) {
    const key = keyFn(item);
    if (!out[key]) out[key] = [];
    out[key].push(item);
  }
  return out;
}

export class Cache {
  constructor(ttlMs) {
    this.ttlMs = ttlMs;
    this.store = new Map();
  }
  get(key) {
    const hit = this.store.get(key);
    if (!hit) return undefined;
    if (Date.now() - hit.at > this.ttlMs) {
      this.store.delete(key);
      return undefined;
    }
    return hit.value;
  }
  set(key, value) {
    this.store.set(key, { value, at: Date.now() });
  }
}
```""")))
prompts.append(("code", "code_fix_bug", P("""This function should return the length of the longest substring without repeating characters, but it gives wrong answers for inputs like "abba". Fix the bug, explain it in one sentence, then give the corrected function with a few test cases.

```python
def longest_unique(s):
    seen = {}
    start = 0
    best = 0
    for i, ch in enumerate(s):
        if ch in seen:
            start = seen[ch] + 1
        seen[ch] = i
        best = max(best, i - start + 1)
    return best
```""")))
prompts.append(("summ", "summ_harrowmere", r("/data/nord/spec/p2.txt")))
prompts.append(("summ", "summ_meeting", P("""Summarise this meeting transcript into a short paragraph followed by a list of action items with owners.

Priya: Okay, let's start. The main thing today is the mobile release. We planned to ship version 3.2 on Thursday, but QA found a crash on older Android phones when the camera permission is denied.
Tom: I looked at it yesterday. It's in the onboarding flow. When permission is denied we still try to open the camera preview, and on Android 10 and below that throws. The fix is small, maybe half a day.
Priya: Can we still make Thursday?
Tom: If I get the fix in today and QA can retest tomorrow morning, yes.
Aisha: QA can retest tomorrow morning. I'll need a build by 9am though, and I want to rerun the full onboarding suite, not just the crash case, because that flow changed a lot this sprint.
Priya: Fair. Marco, how's the release notes and store listing?
Marco: Release notes are drafted. The store screenshots still show the old home screen, so I need the design team to export new ones. I asked Lena on Monday but haven't heard back.
Priya: I'll ping Lena after this. If the screenshots aren't ready by Wednesday we ship with the old ones and update the listing next week.
Marco: That works.
Aisha: One more thing, the analytics event for completed onboarding fires twice on iOS. It's not a crash, but it's inflating our funnel numbers.
Tom: That's probably the same refactor. I can look at it after the camera fix, but it might not make Thursday.
Priya: Let's not block the release on it. Log it, and we'll fix it in 3.2.1. Anything else? No? Thanks everyone.""")))
prompts.append(("summ", "summ_article", P("""Summarise the following article in three sentences for a busy reader.

Cities around the world are experimenting with ways to cool their streets as summers get hotter. The most common approach is planting trees, which shade pavements and release water vapour that lowers the surrounding air temperature. Studies in several European cities found that streets with mature tree cover can be four to six degrees cooler at midday than nearby streets without trees. But trees take years to grow, need water during droughts, and compete for space with underground pipes and cables. Some cities are therefore trying faster measures. Los Angeles has coated hundreds of kilometres of road with a light grey sealant that reflects more sunlight, and early measurements suggest surface temperatures fall by around ten degrees, although air temperatures change much less. Paris is converting schoolyards from asphalt into planted 'oasis' spaces that are opened to the public at weekends and during heatwaves. Seville has revived an old idea from its own history, building shaded walkways and using fountains and underground channels to cool the air in public squares. Researchers caution that no single measure is enough. Reflective surfaces can increase the glare and heat felt by pedestrians, fountains use water that may be scarce, and planting is slow. The most effective plans combine several approaches and target the neighbourhoods where older people and those without air conditioning are most at risk. Several cities now publish heat maps that show which streets get hottest, and use them to decide where to plant first.""")))
prompts.append(("chat", "chat_piano", r("/data/nord/spec/p3.txt")))
prompts.append(("chat", "chat_waking", P("I keep waking up at 4am and can't fall back asleep. What are some practical things I can try over the next few weeks?")))
prompts.append(("chat", "chat_trip", P("I have four days in Japan in late autumn and I've never been before. Should I spend them all in Tokyo or split them with Kyoto? Help me think it through.")))
prompts.append(("math", "math_train", P("A train leaves a station at 9:00 travelling at 80 km/h. A second train leaves the same station on the same track at 10:30 travelling at 120 km/h in the same direction. At what time does the second train catch up with the first, and how far from the station are they? Show your working step by step.")))
prompts.append(("math", "math_shop", P("A shop sells notebooks for $3.50 each and pens for $1.20 each. Maya buys some notebooks and twice as many pens, and spends exactly $41.60. How many notebooks and how many pens did she buy? Solve it step by step.")))
prompts.append(("math", "math_prob", P("Two fair six-sided dice are rolled. What is the probability that the sum is at least 9, given that at least one die shows a 5? Explain each step.")))
json.dump([{"task": t, "name": n, "prompt": p} for t, n, p in prompts], open("/data/nord/spec/dflash/prompts.json", "w"), indent=1)
print(len(prompts))
