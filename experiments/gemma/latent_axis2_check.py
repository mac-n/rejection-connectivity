"""latent_axis2_check.py: Niamh 20:30 "there actually a pattern there blue at top red at bottom and almost everything centrally clustered on axis one ... i dont think its
random?" Is the pattern real, and is it just layer depth? Bluey, 3 Dec 2026. EXPLORATORY, post-freeze."""
import numpy as np
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; NH, H = 1984, 32
W = np.mean([np.load(f"{R}/gemma1/gm__gemma__{c}.npz")["wmean"].astype(np.float32).mean(0) for c in ("t1_rej", "t2_rej")], 0)
big = np.argsort(-(W ** 2).sum(0))[:8]; W[:, big] = 0; Wn = W / np.linalg.norm(W, axis=1, keepdims=True); X = Wn - Wn.mean(0)
_, S, Vt = np.linalg.svd(X, full_matrices=False); XY = X @ Vt[:2].T; layer = np.arange(NH) // H
z = np.load(f"{R}/gemma_M_heads.npz"); M, top, share = z["M"], [int(i) for i in z["top"]], dict(zip([int(i) for i in z["top"]], z["share"]))
rk = lambda a: np.argsort(np.argsort(a)).astype(float); sp = lambda a, b: np.corrcoef(rk(a), rk(b))[0, 1]
out = []; P = lambda s: (print(s, flush=True), out.append(s))
P("AXIS CHECK (Gemma write-direction picture). EXPLORATORY, post-freeze.")
P(f"   axis 1 vs layer: Spearman {sp(XY[:, 0], layer):+.2f}; spread of axis 1, early layers (0-20) SD {XY[layer <= 20, 0].std():.3f} vs later (21-61) {XY[layer > 20, 0].std():.3f}")
P(f"   axis 2 vs layer: Spearman {sp(XY[:, 1], layer):+.2f}; among layers 21-61 only {sp(XY[layer > 20, 1], layer[layer > 20]):+.2f}")
resid = XY[:, 1] - np.array([XY[layer == l, 1].mean() for l in layer])          # axis 2 with each layer's average taken out
tight = [i for i in top if share[i] > 0.5]; loose = [i for i in top if share[i] <= 0.5]
P(f"   hubs on axis 2: tightening mean {XY[tight, 1].mean():+.3f} (layers {sorted(layer[tight])}), loosening {XY[loose, 1].mean():+.3f} (layers {sorted(layer[loose])})")
P(f"   same, layer average removed: tightening {resid[tight].mean():+.3f}, loosening {resid[loose].mean():+.3f}")
tp, lp = [], []
for i in top:
    row = M[i].copy(); row[i] = 0; o = np.argsort(-row); tp += list(o[:12]); lp += list(o[::-1][:12])
tp, lp = np.array(tp), np.array(lp)
P(f"   the hubs' 12 most-tightening partners: axis 2 mean {XY[tp, 1].mean():+.3f}, mean layer {layer[tp].mean():.1f}; 12 most-loosening: {XY[lp, 1].mean():+.3f}, mean layer {layer[lp].mean():.1f}")
P(f"   same, layer average removed: tightening partners {resid[tp].mean():+.4f}, loosening partners {resid[lp].mean():+.4f}")
rng = np.random.default_rng(0); d0 = resid[lp].mean() - resid[tp].mean(); allp = np.concatenate([tp, lp])
null = []
for _ in range(5000):
    s = rng.permutation(allp); null.append(resid[s[len(tp):]].mean() - resid[s[:len(tp)]].mean())
P(f"   loosening minus tightening partners, layer removed: {d0:+.4f}; shuffle null 95% {np.percentile(null, 2.5):+.4f} to {np.percentile(null, 97.5):+.4f}; p {np.mean(np.abs(null) >= abs(d0)):.4f}")
P(f"   what axis 2 is, by layer (mean axis 2): " + ", ".join(f"L{l} {XY[layer == l, 1].mean():+.2f}" for l in range(0, 62, 6)))
open(f"{R}/report_latent_axis2.txt", "w").write("\n".join(out) + "\n")
