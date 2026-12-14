"""rej2_neurons.py: which individual MLP NEURONS respond to a rejection in the history, and did RL change that? Exploratory. Bluey, 22 Nov 2026.
Data: out/neur/nr__<tag>__<cond>.npz (mean activation of each of 32 x 11,008 neurons over the 64 start-of-thinking tokens; identical tokens).
A neuron's effect is weighted by the size of its output direction: d(write) = change in activation x |down_proj column|  (units of residual norm).
Contrasts: rejection vs neutral; verdict part (rej - tha); instruction part (tha - neu). Mean over the three texts. Words: the neuron's output
direction through the J-lens for its layer and the unembedding (direction only), signed by the direction the neuron moved."""
import numpy as np, glob, os, json, torch
from safetensors import safe_open
from transformers import AutoTokenizer
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True)); ARMS = ["rej", "tha", "neu"]
def nact(tag, pre, t, fb):
    acc = 0
    for x in ARMS:
        z = np.load(f"out/neur/nr__{tag}__{pre}t{t}_{x}_{fb}.npz"); o = np.argsort(z["si"]); acc = acc + z["nmean"][o].astype(np.float32) / 3
    return acc                                                             # 34 x 32 x 11008
def weights(repo):
    d = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--allenai--{repo}/snapshots/*/"))[0]; idx = json.load(open(d + "model.safetensors.index.json"))["weight_map"]; W = {}
    for l in range(32):
        k = f"model.layers.{l}.mlp.down_proj.weight"
        with safe_open(d + idx[k], "pt") as f: W[l] = f.get_tensor(k).float()
    with safe_open(d + idx["lm_head.weight"], "pt") as f: WU = f.get_tensor("lm_head.weight").float()
    with safe_open(d + idx["model.norm.weight"], "pt") as f: wn = f.get_tensor("model.norm.weight").float()
    return W, WU, wn
WD, WU, wn = weights("Olmo-3-7B-Think"); CN = np.stack([WD[l].norm(dim=0).numpy() for l in range(32)])       # 32 x 11008 column norms
LENS = torch.load(os.path.expanduser("~/Documents/connectome/results/frames/jlens/olmo3_7b_think_lens100.pt"), map_location="cpu", weights_only=False)["J"]; tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
def words(l, n, sign, k=9):
    v = WD[l][:, n] * sign
    if l in LENS: v = LENS[l].float() @ v
    lg = WU @ (wn * v); return " ".join(repr(tok.decode([i]))[1:-1].strip() or "_" for i in lg.topk(k).indices.tolist())
nm = lambda l, n: f"L{l}N{n}"
for t in (7, 1):
    A = {(tag, fb): nact(tag, "", t, fb) for tag in ("dpo", "final") for fb in ARMS}
    P(f"\n################ turn {t}, system prompt on ################")
    for cn, (x, y) in (("REJECTION vs NEUTRAL", ("rej", "neu")), ("VERDICT part (rejection vs think-harder)", ("rej", "tha")), ("INSTRUCTION part (think-harder vs neutral)", ("tha", "neu"))):
        d = (A[("final", x)] - A[("final", y)]); m = d.mean(0) * CN; cons = (np.sign(d) == np.sign(d.mean(0))).sum(0); dd = (A[("dpo", x)] - A[("dpo", y)]).mean(0) * CN
        ok = cons >= 32; score = np.abs(m) * ok; flat = np.argsort(-score.ravel())[:14]
        P(f"\n== {cn}: after-RL model. Neurons whose write changes by 0.5+ with 32+ of 34 conversations agreeing: {int((score > .5).sum())}; by 0.2+: {int((score > .2).sum())}. Same pattern before RL: r = {np.corrcoef(m.ravel(), dd.ravel())[0, 1]:.2f}")
        P("   by layer (count of neurons changing 0.2+): " + " ".join(str(int((score[l] > .2).sum())) for l in range(32)))
        for f in flat:
            l, n = divmod(int(f), 11008); s = np.sign(m[l, n])
            P(f"   {nm(l, n):11s} {'UP  ' if s > 0 else 'DOWN'} write change {m[l, n]:+.2f} (before RL {dd[l, n]:+.2f}); activation {A[('final', y)][:, l, n].mean():+.2f} -> {A[('final', x)][:, l, n].mean():+.2f} | pushes toward: {words(l, n, s)}")
    V = {tag: (A[(tag, "rej")] - A[(tag, "tha")]) for tag in ("dpo", "final")}; I = {tag: (A[(tag, "tha")] - A[(tag, "neu")]) for tag in ("dpo", "final")}
    rv = (V["final"] - V["dpo"]); ri = (I["final"] - I["dpo"]); mv, mi = rv.mean(0) * CN, ri.mean(0) * CN; cons = (np.sign(rv) == np.sign(rv.mean(0))).sum(0); score = np.abs(mv) * (cons >= 32)
    P(f"\n== RL's change to the VERDICT response, by size (32+ of 34 agreeing). Whole-population size: verdict before RL {np.sqrt(((V['dpo'].mean(0) * CN) ** 2).mean()):.4f}, RL change {np.sqrt((mv ** 2).mean()):.4f}; instruction before RL {np.sqrt(((I['dpo'].mean(0) * CN) ** 2).mean()):.4f}, RL change {np.sqrt((mi ** 2).mean()):.4f}")
    for f in np.argsort(-score.ravel())[:12]:
        l, n = divmod(int(f), 11008); s = np.sign(mv[l, n])
        P(f"   {nm(l, n):11s} verdict write change before RL {V['dpo'][:, l, n].mean() * CN[l, n]:+.2f} -> after {V['final'][:, l, n].mean() * CN[l, n]:+.2f}; RL change to INSTRUCTION {mi[l, n]:+.2f} | {words(l, n, s)}")
    open("out/rej2_report_neurons.txt", "w").write("\n".join(out) + "\n")
