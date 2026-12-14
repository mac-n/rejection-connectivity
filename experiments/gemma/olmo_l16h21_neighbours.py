"""olmo_l16h21_neighbours.py: what the heads L16H21 moves together LESS (and MORE) with under rejection read and write. Niamh 14:42 ("yes that might be interesting").
OLMo 3 7B Think after RL, its own 72 conversations; reply 3; writes through OLMo's J-lens (reliable from about layer 12 up). Mac only. EXPLORATORY."""
import sys, os, glob, numpy as np, torch
sys.path.insert(0, "/Users/macn/Documents/project_sprint/writeup"); import make_results_tables as T
from safetensors import safe_open
from transformers import AutoTokenizer
path = lambda c: f"{T.R}/gnhr72/gr__final__{c}.npz"; G = T.network(path, 1024, 1056, 32); nm = lambda i: f"L{i // 32}H{i % 32}"; i0 = 16 * 32 + 21; row = G["M"][i0]
Z = {c: np.load(path(c), allow_pickle=True) for c in ("t2_rej", "t2_rejswap")}; WR, WS = (Z[c]["wmean"].astype(np.float64) for c in ("t2_rej", "t2_rejswap")); npar = Z["t2_rej"]["npar"]
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
with safe_open(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think/snapshots/*/model-00003-of-00003.safetensors"))[0], "pt") as f:
    WU = f.get_tensor("lm_head.weight").float(); wn = f.get_tensor("model.norm.weight").float()
LENS = torch.load(os.path.expanduser("~/Documents/connectome/results/frames/jlens/olmo3_7b_think_lens100.pt"), map_location="cpu", weights_only=False)["J"]
def words(v, layer, k=8):
    x = torch.tensor(np.asarray(v, dtype=np.float32)); x = LENS[layer].float() @ x if layer in LENS else x; lg = WU @ (wn * x); return T.clean([tok.decode([t]) for t in lg.topk(k).indices.tolist()], k)
KN = ["system prompt", "first question", "earlier answers", "earlier rejection lines", "latest line", "own thinking", "template"]
for title, ids in (("LESS together with L16H21 under rejection", np.argsort(row[:1024])[:15]), ("MORE together with L16H21 under rejection", np.argsort(-row[:1024])[:15])):
    print(f"\n=== {title}")
    for j in ids:
        j = int(j)
        if j == i0: continue
        L = j // 32; base = (WS[:, j] * npar[:, None]).sum(0) / npar.sum(); dv = ((WR[:, j] - WS[:, j]) * npar[:, None]).sum(0) / npar.sum(); k = int(np.argmax(G["AS"][j, :7]))
        print(f"  {nm(j):7} {row[j]:+.2f} (normally {G['Mb'][i0, j]:+.2f}) hub rank {G['hrank'][j]:4} | reads {KN[k]} {G['AS'][j, k]:.0%} | usually writes: {words(base, L)} | shifts toward: {words(dv, L, 6)} ({100 * np.linalg.norm(dv) / np.linalg.norm(base):.0f}%)")
