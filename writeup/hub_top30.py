"""hub_top30.py: each showcase hub's 30 strongest changed partners (|change in correlation| under rejection; the project's usual partner rule), with layers.
For the faint "other partners" lines in the hub diagrams (Niamh 14:37 4 Dec: "opetion 2. and yeah maybe just faint grey lines or something so as not to add clutter").
Data from 3 Dec (before the freeze line); no new results.  -> writeup/hub_top30.json"""
import sys, json, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import make_results_tables as T
out = {}
GO = T.network(lambda c: f"{T.R}/gnhr72/gr__final__{c}.npz", 1024, 1056, 32)
GG = T.network(lambda c: f"{T.R}/gemma1/gm__gemma__{c}.npz", 1984, 1984 + 62, 32)
for key, G, L, h in (("olmo_L16H21", GO, 16, 21), ("gemma_L30H14", GG, 30, 14), ("gemma_L50H1", GG, 50, 1), ("gemma_L51H10", GG, 51, 10)):
    i0 = L * 32 + h; row = G["M"][i0][:G["NH"]].copy(); row[i0] = 0
    out[key] = [[f"L{j // 32}H{j % 32}", int(j // 32), round(float(row[j]), 3)] for j in np.argsort(-np.abs(row))[:30]]
    e = sum(p[1] < L for p in out[key]); s = sum(p[1] == L for p in out[key]); print(key, "earlier", e, "same", s, "later", 30 - e - s)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hub_top30.json"), "w"), indent=0)
