"""rej2_connectome.py: the same verdict / instruction question asked of the CONNECTOME (Niamh's method), swap conditions only.
Per item: FC = Pearson over the 64 scored tokens of the 1,056 node activities (z-scored; with and without global-signal regression).
verdict dC = FC(fb rej) - FC(fb tha); instruction dC = FC(fb tha) - FC(fb neu); each averaged over the three text arms.
R = size of (final - dpo) change in dC / size of dC before RL. Sizes are split-half cross-validated norms (odd vs even items), so noise
does not inflate them: size^2 = <mean over odd items, mean over even items> / n_edges. Bluey, 22 Nov 2026 (advisor's check). Post hoc relative to the frozen plan."""
import numpy as np
DIRS = ["rej2", "rej2b", "rej2c"]; ARMS = ["rej", "tha", "neu"]; out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True))
def acts(tag, cond):
    xs, si = [], []
    for d in DIRS:
        z = np.load(f"out/{d}/rd__{tag}__{cond}.npz"); xs.append(z["act"].astype(np.float32)); si.append(z["si"])
    return np.concatenate(xs)[np.argsort(np.concatenate(si))]
def fc(a, gsr):                                  # a [64, 1056]
    z = (a - a.mean(0)) / (a.std(0) + 1e-8)
    if gsr: g = z.mean(1, keepdims=True); z = z - g * (g * z).sum(0) / ((g * g).sum() + 1e-8); z = (z - z.mean(0)) / (z.std(0) + 1e-8)
    return (z.T @ z) / len(z)
iu = np.triu_indices(1056, 1)
def contrast(tag, pre, t, gsr):                  # -> V [34, E], I [34, E]
    F = {}
    for fb in ARMS:
        acc = 0
        for x in ARMS:
            A = acts(tag, f"{pre}t{t}_{x}_{fb}"); acc = acc + np.stack([fc(A[i], gsr)[iu] for i in range(34)])
        F[fb] = acc / 3
    return F["rej"] - F["tha"], F["tha"] - F["neu"]
def cv(X, Y=None):                               # cross-validated <mean X, mean Y> per edge
    Y = X if Y is None else Y; return float((X[::2].mean(0) * Y[1::2].mean(0)).mean() + (X[1::2].mean(0) * Y[::2].mean(0)).mean()) / 2
sz = lambda X: np.sign(cv(X)) * np.sqrt(abs(cv(X)))
P("size = cross-validated RMS over edges of the mean change in correlation. R = size of RL's change / size before RL.")
P("cond     gsr | VERDICT: size before RL, after RL, RL change, R, r(before, after) | INSTRUCTION: same")
for gsr in (True, False):
    for pre in ("", "s0_"):
        for t in (1, 7):
            Vd, Id = contrast("dpo", pre, t, gsr); Vf, If = contrast("final", pre, t, gsr); s = []
            for d, f in ((Vd, Vf), (Id, If)):
                s.append(f"{sz(d):.4f} {sz(f):.4f} {sz(f - d):.4f}  R={sz(f - d) / sz(d):.2f}  r={cv(d, f) / np.sqrt(abs(cv(d) * cv(f))):.2f}")
            P(f"{pre or 's1_'}t{t}   {'GSR' if gsr else 'raw'} | " + " | ".join(s))
open("out/rej2_report_connectome.txt", "w").write("\n".join(out) + "\n")
