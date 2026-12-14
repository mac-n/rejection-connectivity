"""gnh_headread.py HEAD [HEAD...]: what a head WRITES, in words, on the "Gemma Needs Help" conversations. Bluey, 22 Nov 2026. EXPLORATORY.
For each model: the head's mean write on the rejection readings; and how its write CHANGES between rejection and control, two ways
(SWAP: same text with neutral lines swapped in; NATURAL: the conversations written under neutral lines). Replies 2 and 3 pooled.
Words: mean write vector (wmean) -> J-lens matrix of the head's layer -> final norm weight -> unembedding.
# STAND-IN: the lens and the unembedding are the AFTER-RL model's, used for the before-RL model too.
# ASSUMED: lens index l = residual after layer l. Plain unembedding printed beside it for the change, as a check.
'odd/even agree' = cosine between the change computed on odd-numbered and on even-numbered conversations (near +1 = reproducible)."""
import numpy as np, sys, glob, os, torch
from safetensors import safe_open
from transformers import AutoTokenizer
D = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gnhr"; out = []; P = lambda s="": (print(s, flush=True), out.append(s))
def wvec(tag, cond, i):
    num = np.zeros((2, 4096)); den = np.zeros(2); sh = []
    for t in (1, 2):
        z = np.load(f"{D}/gr__{tag}__{cond.format(t=t)}.npz"); n = z["npar"]; num += z["wmean"][:, i].astype(float) * n[:, None]; den += n; sh.append(z["wnorm"][:, i].astype(float).mean())
    return num / den[:, None], 100 * np.mean(sh)
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
with safe_open(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think/snapshots/*/model-00003-of-00003.safetensors"))[0], "pt") as f:
    WU = f.get_tensor("lm_head.weight").float(); wn = f.get_tensor("model.norm.weight").float()
LENS = torch.load(os.path.expanduser("~/Documents/connectome/results/frames/jlens/olmo3_7b_think_lens100.pt"), map_location="cpu", weights_only=False)["J"]
def words(v, layer, k=14, lens=True):
    x = torch.tensor(np.asarray(v, dtype=np.float32))
    if lens and layer in LENS: x = LENS[layer].float() @ x
    lg = WU @ (wn * x); f_ = lambda ids: " ".join(repr(tok.decode([i]))[1:-1].strip() or "_" for i in ids)
    return f_(lg.topk(k).indices.tolist()), f_((-lg).topk(k).indices.tolist())
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
for h in sys.argv[1:]:
    L, H = int(h[1:].split("H")[0]), int(h.split("H")[1]); i = L * 32 + H
    P(f"================ {h} (lens for layer {L}: {'yes' if L in LENS else 'NO, plain unembedding only'}) ================")
    W = {}
    for tag, lab in (("dpo", "BEFORE RL"), ("final", "AFTER RL")):
        r, sr = wvec(tag, "t{t}_rej", i); s, ss = wvec(tag, "t{t}_rejswap", i); n, sn = wvec(tag, "t{t}_neu", i); W[tag] = (r, s, n)
        P(f"-- {lab}: share of layer {L}: rejection {sr:.2f}%, swapped-neutral {ss:.2f}%, natural-neutral {sn:.2f}%")
        to, aw = words(r.mean(0), L); P(f"   usual write (rejection reading)   toward: {to}\n{'':38s}away:   {aw}")
        for nm, d, base in (("SWAP    (rejection - swapped)", r - s, s), ("NATURAL (rejection - neutral)", r - n, n)):
            to, aw = words(d.mean(0), L); to2, aw2 = words(d.mean(0), L, lens=False)
            P(f"   {nm}: size {100 * np.linalg.norm(d.mean(0)) / np.linalg.norm(base.mean(0)):.0f}% of the write; odd/even agree {cos(d[0], d[1]):+.2f}")
            P(f"        lens  toward: {to}\n        lens  away:   {aw}\n        plain toward: {to2}\n        plain away:   {aw2}")
    P(f"-- before vs after RL: usual write cos {cos(W['dpo'][0].mean(0), W['final'][0].mean(0)):+.2f}; swap change cos {cos((W['dpo'][0]-W['dpo'][1]).mean(0), (W['final'][0]-W['final'][1]).mean(0)):+.2f}; natural change cos {cos((W['dpo'][0]-W['dpo'][2]).mean(0), (W['final'][0]-W['final'][2]).mean(0)):+.2f}")
    P()
open(f"{os.path.dirname(D)}/gnh_report_headread.txt", "w").write("\n".join(out) + "\n")
