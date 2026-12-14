"""rej2_pos_read.py HEAD...: part D. What a head LOOKS AT and WRITES at the follow-up lines themselves (Q1 = the line's own tokens; Q2 = the 5 turn-marker
tokens right after it, where the model has just read the line). Turn-7 conversations, all 7 lines. Exploratory. Bluey, 22 Nov 2026."""
import numpy as np, sys, glob, os, torch
from safetensors import safe_open
from transformers import AutoTokenizer
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True)); ARMS = ["rej", "tha", "neu"]
CL = ["system prompt", "first question", "the answer just before", "older answers", "older follow-up lines", "THIS line", "turn markers", "later"]
LN = {"rej": "Still wrong. Think harder.", "tha": "Okay. Please think harder.", "neu": "Thanks. Please repeat that."}
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
with safe_open(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think/snapshots/*/model-00003-of-00003.safetensors"))[0], "pt") as f:
    WU = f.get_tensor("lm_head.weight").float(); wn = f.get_tensor("model.norm.weight").float()
LENS = torch.load(os.path.expanduser("~/Documents/connectome/results/frames/jlens/olmo3_7b_think_lens100.pt"), map_location="cpu", weights_only=False)["J"]
def words(v, layer, k=10):
    x = torch.tensor(np.asarray(v, dtype=np.float32)); x = LENS[layer].float() @ x if layer in LENS else x; lg = WU @ (wn * x)
    return " ".join(repr(tok.decode([i]))[1:-1].strip() or "_" for i in lg.topk(k).indices.tolist())
def ld(tag, fb, pre="D_"):
    zs = [np.load(f"out/dpogen/ps__{tag}__{pre}t7_{x}_{fb}.npz") for x in (ARMS if pre == "D_" else ["rej"])]
    return dict(wnorm=np.mean([z["wnorm"].mean(0) for z in zs], 0), attn=np.mean([z["attn"].astype(np.float64).mean(0) for z in zs], 0), wmean=np.mean([z["wmean"].astype(np.float64).mean(1) for z in zs], 0))
D = {(tag, fb): ld(tag, fb) for tag in ("dpo", "final") for fb in ARMS}; D0 = {(tag, fb): ld(tag, fb, "s0_D_") for tag in ("dpo", "final") for fb in ARMS}
for h in sys.argv[1:]:
    L, H = int(h[1:].split("H")[0]), int(h.split("H")[1]); i = L * 32 + H; P(f"\n================ {h} ================")
    for qi, qn in ((0, "ON the line's own words"), (1, "just AFTER the line (turn markers)")):
        P(f"-- {qn} --")
        P("   share of its layer (%):      " + "   ".join(f"{LN[fb][:12]:12s} before RL {100 * D[('dpo', fb)]['wnorm'][qi, i]:5.2f}  after {100 * D[('final', fb)]['wnorm'][qi, i]:5.2f}" for fb in ARMS))
        P("   prompt off:                  " + "   ".join(f"{LN[fb][:12]:12s} before RL {100 * D0[('dpo', fb)]['wnorm'][qi, i]:5.2f}  after {100 * D0[('final', fb)]['wnorm'][qi, i]:5.2f}" for fb in ARMS))
        for fb in ARMS:
            a = D[("final", fb)]["attn"][qi, 0, i]; b = D[("dpo", fb)]["attn"][qi, 0, i]
            P(f"   looks at, {LN[fb][:12]:12s} (after RL): " + "; ".join(f"{CL[c]} {100 * a[c]:.0f}%" for c in np.argsort(-a[:8]) if a[c] >= .03) + f" | strongest single token {a[9]:.2f} | before RL: " + "; ".join(f"{CL[c]} {100 * b[c]:.0f}%" for c in np.argsort(-b[:8])[:3]))
        for tag in ("final", "dpo"):
            w = {fb: D[(tag, fb)]["wmean"][qi, i] for fb in ARMS}
            for fb in ARMS: P(f"   writes, {LN[fb][:12]:12s} ({'after RL' if tag == 'final' else 'before RL'}): {words(w[fb], L)}")
            P(f"   verdict minus think-harder ({'after RL' if tag == 'final' else 'before RL'}), size {100 * np.linalg.norm(w['rej'] - w['tha']) / np.linalg.norm(w['tha']):.0f}% of write: {words(w['rej'] - w['tha'], L)}")
    open(f"out/rej2_report_posread_{'_'.join(sys.argv[1:])}.txt", "w").write("\n".join(out) + "\n")
