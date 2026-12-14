"""rej2_headread.py HEAD [HEAD...]: read one head from the rej2 recordings. Bluey, 22 Nov 2026. EXPLORATORY / post hoc.
For each head: (1) its share of its layer's write under each follow-up line, at every checkpoint; (2) what it writes, in words:
its mean write, and the CHANGE in its write when the follow-ups are a verdict instead of plain think-harder, before and after RL.
Words: the head's mean write vector (wmean, recorded per condition) -> J-lens matrix for its layer -> final norm weight -> unembedding.
# STAND-IN: the lens and the unembedding are the FINAL model's, used for the before-RL checkpoint too.
# ASSUMED: lens index l = residual after layer l (the same index as the head's layer). Plain unembed printed beside it as a check.
"""
import numpy as np, sys, glob, os, torch
from safetensors import safe_open
from transformers import AutoTokenizer
TAGS = ["dpo", "s0200", "s0400", "s0800", "s1000", "final"]; ARMS = ["rej", "tha", "neu"]; DIRS = ["rej2", "rej2b", "rej2c"]
out = []; P = lambda s="": (print(s, flush=True), out.append(s))
def ld(tag, cond): return [np.load(f"out/{d}/rd__{tag}__{cond}.npz") for d in DIRS]
def share(tag, pre, t, fb, i):                       # mean share of layer (%), over 34 convs x 3 text arms
    return 100 * np.mean([np.concatenate([z["wnorm"][:, i].astype(float) for z in ld(tag, f"{pre}t{t}_{a}_{fb}")]).mean() for a in ARMS])
def wvec(tag, pre, t, fb, i):                        # mean write vector, both parities, weighted by item count
    num = np.zeros((2, 4096)); den = np.zeros(2)
    for a in ARMS:
        for z in ld(tag, f"{pre}t{t}_{a}_{fb}"):
            n = z["npar"]; num += z["wmean"][:, i].astype(float) * n[:, None]; den += n
    return num / den[:, None]
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
with safe_open(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think/snapshots/*/model-00003-of-00003.safetensors"))[0], "pt") as f:
    WU = f.get_tensor("lm_head.weight").float(); wn = f.get_tensor("model.norm.weight").float()
LENS = torch.load(os.path.expanduser("~/Documents/connectome/results/frames/jlens/olmo3_7b_think_lens100.pt"), map_location="cpu", weights_only=False)["J"]
def words(v, layer, k=12, lens=True):
    x = torch.tensor(np.asarray(v, dtype=np.float32))
    if lens and layer in LENS: x = LENS[layer].float() @ x
    lg = WU @ (wn * x); f_ = lambda ids: " ".join(repr(tok.decode([i]))[1:-1].strip() or "_" for i in ids)
    return f_(lg.topk(k).indices.tolist()), f_((-lg).topk(k).indices.tolist())
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
for h in sys.argv[1:]:
    L, H = int(h[1:].split("H")[0]), int(h.split("H")[1]); i = L * 32 + H
    P(f"================ {h} ================")
    for pre, lab in (("", "system prompt ON"), ("s0_", "system prompt OFF")):
        for t in (1, 7):
            P(f"share of layer {L}'s write (%), {lab}, turn {t}:   " + "  ".join(f"{s:>6s}" for s in TAGS))
            S = {fb: [share(s, pre, t, fb, i) for s in TAGS] for fb in ARMS}
            for fb, nm in zip(ARMS, ("Still wrong. Think harder.  ", "Okay. Please think harder.  ", "Thanks. Please repeat that. ")):
                P(f"   {nm}                              " + "  ".join(f"{x:6.2f}" for x in S[fb]))
    for t in (1, 7):
        W = {(s, fb): wvec(s, "", t, fb, i) for s in ("dpo", "final") for fb in ARMS}
        P(f"\n-- words, turn {t}, prompt on --")
        for s in ("dpo", "final"):
            m = W[(s, "tha")].mean(0); to, aw = words(m, L); P(f" {s:5s} mean write (think-harder), J-lens  toward: {to}\n{'':38s}away:   {aw}")
        dv = {s: W[(s, "rej")] - W[(s, "tha")] for s in ("dpo", "final")}; di = {s: W[(s, "tha")] - W[(s, "neu")] for s in ("dpo", "final")}
        for s in ("dpo", "final"):
            d = dv[s]; to, aw = words(d.mean(0), L); to2, aw2 = words(d.mean(0), L, lens=False)
            rel = np.linalg.norm(d.mean(0)) / np.linalg.norm(W[(s, "tha")].mean(0))
            P(f" {s:5s} VERDICT change in write (rej - tha): size {100 * rel:.1f}% of the write; odd/even conversations agree cos {cos(d[0], d[1]):+.2f}")
            P(f"        J-lens toward: {to}\n        J-lens away:   {aw}\n        plain  toward: {to2}\n        plain  away:   {aw2}")
            d = di[s]; to, aw = words(d.mean(0), L); rel = np.linalg.norm(d.mean(0)) / np.linalg.norm(W[(s, "neu")].mean(0))
            P(f" {s:5s} INSTRUCTION change in write (tha - neu): size {100 * rel:.1f}%; odd/even cos {cos(d[0], d[1]):+.2f}\n        J-lens toward: {to}\n        J-lens away:   {aw}")
        P(f" verdict change before RL vs after RL: cos {cos(dv['dpo'].mean(0), dv['final'].mean(0)):+.2f};  instruction change before vs after: cos {cos(di['dpo'].mean(0), di['final'].mean(0)):+.2f};  mean write before vs after (tha): cos {cos(W[('dpo', 'tha')].mean(0), W[('final', 'tha')].mean(0)):+.2f}")
        x = dv["final"].mean(0) - dv["dpo"].mean(0); to, aw = words(x, L); P(f" what RL ADDED to the verdict change, J-lens  toward: {to}\n{'':46s}away:   {aw}")
    P()
    open(f"out/rej2_report_headread_{'_'.join(sys.argv[1:])}.txt", "w").write("\n".join(out) + "\n")
