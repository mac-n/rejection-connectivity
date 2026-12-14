"""rej1_control_R.py: POST HOC control (written after seeing rej1's A2; not pre-registered). Bluey, 21 Nov 2026.
A2 found R ~ 0.6 for (checkpoint - DPO) x (rejection - neutral) with the system prompt on. Is that specific to rejection, or does EVERY
contrast measured with the prompt on show R ~ 0.6, simply because RL changed how the network runs under its training prompt?
Same R as rej1_analyse.py (GSR), for control contrasts that contain no rejection."""
import numpy as np, os
O = os.path.dirname(os.path.abspath(__file__)) + "/out"; IU = np.triu_indices(1056, 1)
def E(tag, cond):
    X = np.load(f"{O}/act__{tag}__{cond}.npz")["act"].astype(np.float64)
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
    Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8)
    return (np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1])[:, IU[0], IU[1]].astype(np.float32)
rms = lambda v: float(np.sqrt(np.mean(v.astype(np.float64) ** 2)))
def sh(D): return float(np.corrcoef(D[0::2].mean(0), D[1::2].mean(0))[0, 1])
def db(D): return float(np.sqrt(max(0.0, np.mean(D[0::2].mean(0).astype(np.float64) * D[1::2].mean(0).astype(np.float64)))))
CON = [("rejection - neutral, k=7", "rej7", "neu7"), ("rejection - neutral, k=1", "rej1", "neu1"),
       ("CONTROL history: 7 neutral rounds - none", "neu7", "k0"), ("CONTROL history: 1 neutral round - none", "neu1", "k0"),
       ("CONTROL depth: 7 neutral - 1 neutral", "neu7", "neu1"), ("CONTROL depth: 7 rejections - 1 rejection", "rej7", "rej1"),
       ("CONTROL wording: Soligo rejection - FW rejection, k=7", "rejS7", "rej7")]
for t in ("final", "s0400"):
    print(f"\n{t} vs dpo:   R = |interaction| / |DPO's own effect|   (debiased R)   split-half of the interaction   |DPO effect|")
    for s in (1, 0):
        for name, x, y in CON:
            b = E("dpo", f"s{s}_{x}") - E("dpo", f"s{s}_{y}"); d = (E(t, f"s{s}_{x}") - E(t, f"s{s}_{y}")) - b
            print(f"  prompt {'ON ' if s else 'off'} {name:52} R {rms(d.mean(0)) / rms(b.mean(0)):.3f} ({db(d) / max(db(b), 1e-12):.3f})  split-half {sh(d):+.2f}  |DPO| {rms(b.mean(0)):.4f}")
