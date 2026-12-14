"""olmo_network_readwrite.py: her step 4 for the OLMo rejection NETWORK: what the hub heads and their shared partners look at, and what they write. Mac only. Bluey, 30 Nov 2026. EXPLORATORY.
Niamh, 10:24: "would you mind running that on the partner heads for olmo?" From the 72-conversation recordings (after-RL model), rejection lines against the neutral swap, same text.
LOOK: share of each head's attention by kind of token, from the scored tokens of replies 2 and 3.
WRITE: the change in the head's mean write vector (rejection - swap), read as words through the J-lens for its layer, then the final norm and the unembedding (as rej2_headread.py);
       the plain unembed is printed beside it as a check. 'size' = the change relative to the head's write under the neutral swap; 'odd/even' = agreement between the two halves of the conversations."""
import numpy as np, glob, os, torch
from safetensors import safe_open
from transformers import AutoTokenizer
d = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gnhr72"; H = 32; tag = "final"; out = []; P = lambda s="": (print(s), out.append(s)); idx = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
HEADS = [("hub", "L16H21"), ("hub", "L16H23"), ("hub", "L15H16"), ("hub", "L3H28"), ("partner of 7 of the top 8 hubs", "L7H29"), ("shared partner", "L6H30"), ("shared partner", "L18H25"), ("shared partner", "L20H28"), ("shared partner", "L9H22"),
         ("shared partner", "L12H30"), ("shared partner", "L10H29"), ("shared partner", "L4H9"), ("shared partner", "L1H1")]
KINDS = ["system prompt", "first question", "earlier answers", "earlier rejection lines", "LATEST rejection line", "own thinking", "template"]
Z = {c: np.load(f"{d}/gr__{tag}__{c}.npz", allow_pickle=True) for c in ("t1_rej", "t2_rej", "t1_rejswap", "t2_rejswap")}
att = lambda kind: np.mean([Z[f"{t}_{kind}"]["attn"].astype(np.float32).mean(0) for t in ("t1", "t2")], 0)            # heads x 10
def wv(kind):                                   # parity x heads x D, weighted by item count over the two replies
    num = 0; den = 0
    for t in ("t1", "t2"):
        z = Z[f"{t}_{kind}"]; n = z["npar"]; num = num + z["wmean"].astype(np.float64) * n[:, None, None]; den = den + n
    return num / den[:, None, None]
AR, AS, WR, WS = att("rej"), att("rejswap"), wv("rej"), wv("rejswap")
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
with safe_open(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think/snapshots/*/model-00003-of-00003.safetensors"))[0], "pt") as f:
    WU = f.get_tensor("lm_head.weight").float(); wn = f.get_tensor("model.norm.weight").float()
LENS = torch.load(os.path.expanduser("~/Documents/connectome/results/frames/jlens/olmo3_7b_think_lens100.pt"), map_location="cpu", weights_only=False)["J"]
def words(v, layer, k=10, lens=True):
    x = torch.tensor(np.asarray(v, dtype=np.float32))
    if lens and layer in LENS: x = LENS[layer].float() @ x
    lg = WU @ (wn * x); f_ = lambda ids: " ".join(repr(tok.decode([i]))[1:-1].strip() or "_" for i in ids); return f_(lg.topk(k).indices.tolist()), f_((-lg).topk(k).indices.tolist())
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
P(f"OLMo 3 7B Think (after RL), 72 conversations, replies 2 and 3. Rejection lines vs the neutral swap in the same place. EXPLORATORY.\n")
P("WHERE THEY LOOK: share of attention under rejection (and under the neutral swap, where it differs by 0.01 or more)")
for role, h in HEADS:
    i = idx(h); P(f"  {h:7} ({role}): " + " | ".join(f"{k} {AR[i, c]:.2f}" + (f" (swap {AS[i, c]:.2f})" if abs(AR[i, c] - AS[i, c]) >= 0.01 else "") for c, k in enumerate(KINDS)) + f" | focus {AR[i, 8]:.2f}")
P("\nWHAT THEY WRITE: the change in each head's write under rejection (rejection - swap)")
for role, h in HEADS:
    i = idx(h); L = i // H; dv = WR[:, i] - WS[:, i]; m = dv.mean(0); rel = np.linalg.norm(m) / np.linalg.norm(WS[:, i].mean(0)); to, aw = words(m, L); to2, aw2 = words(m, L, lens=False); base_to, _ = words(WS[:, i].mean(0), L)
    P(f"  {h:7} ({role}): size {100 * rel:.0f}%, odd/even {cos(dv[0], dv[1]):+.2f}\n      J-lens toward: {to}\n      J-lens away:   {aw}\n      plain  toward: {to2}\n      what it usually writes (neutral swap, J-lens): {base_to}")
open("/Users/macn/Documents/project_sprint/experiments/rej2/out/gnh_report_network_readwrite_72conv.txt", "w").write("\n".join(out) + "\n")
