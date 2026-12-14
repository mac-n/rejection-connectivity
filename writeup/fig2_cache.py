"""fig2_cache.py: the numbers behind the hub-vs-loudness figure (same as make_figures.fig2), saved once so new versions can be drawn quickly. Bluey, 3 Dec 2026."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import make_results_tables as T
_, Gg = T.gemma(); Go = T.network(lambda c: f"{T.R}/gnhr72/gr__final__{c}.npz", 1024, 1056, 32)
out = {}
for key, G in (("Gemma", Gg), ("OLMo", Go)):
    NH = G["NH"]; P_, _ = T.partners(G)
    out[key] = dict(NH=NH, H=G["H"], hrank=[G["hrank"][i] for i in range(NH)], lrank=[G["lrank"][i] for i in range(NH)], h=[float(x) for x in G["h"][:NH]],
                    tight=[i for i in G["top"] if G["share"][i] > 0.5], loose=[i for i in G["top"] if G["share"][i] <= 0.5], partners=P_, found=T.FOUND)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig2_cache.json"), "w"))
print({k: (len(v["tight"]), len(v["loose"]), len(v["partners"])) for k, v in out.items()})
