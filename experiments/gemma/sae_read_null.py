"""sae_read_null.py: control for sae_read_heads.py. Do the safety/crisis features show up for EVERY head's rejection shift near layer 28, or only for the hubs?
All 160 heads in layers 26 to 30, same reading. For each feature: in how many heads' top 12 it appears. Mac only. EXPLORATORY."""
import sys, os, json, numpy as np
sys.argv = ["x"]; exec(open("/Users/macn/Documents/project_sprint/experiments/gemma/sae_read_heads.py").read().split("for s in sys.argv[1:]:")[0])
NL0, NL1 = map(int, os.environ.get("NULL_LAYERS", "26-30").split("-")); heads = list(range(NL0 * H, (NL1 + 1) * H)); TOPS = {}; D = {}
for i in heads:
    shift = (SR[:, i].sum(0) / nR.sum()) - (SS[:, i].sum(0) / nS.sum()); d = (shift @ W) / th; D[i] = d; TOPS[i] = set(np.argsort(-d)[:12].tolist())
from collections import Counter
c = Counter(k for s in TOPS.values() for k in s)
print(f"features most often in a head's top 12 (of {len(heads)} heads in layers {NL0}-{NL1}):")
for k, n in c.most_common(15): print(f"  f{k:<6} in {n:3} heads  {label(k)}")
for f in (1287, 2338, 4601, 342, 2359, 1980, 510, 3363, 9953, 1852, 4245):
    v = np.array([D[i][f] for i in heads]); hub = {"L28H15": D[28 * 32 + 15][f], "L28H6": D[28 * 32 + 6][f], "L30H14": D[30 * 32 + 14][f]}
    print(f"  f{f:<6} {label(f)[:50]:50} heads with a positive push: {np.mean(v > 0):.0%}; median {np.median(v):+.3f}; hubs " + ", ".join(f"{k} {x:+.3f} (rank {int((v > x).sum()) + 1})" for k, x in hub.items()))
json.dump(lab, open(CACHE, "w"), indent=0)
