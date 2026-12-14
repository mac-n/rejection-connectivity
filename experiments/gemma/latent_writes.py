"""latent_writes.py: Niamh 20:24 "the model's own latent space ... maybe the diagram would just be a ginormous mess!!! probably!! but maybe it would tell us something
interesting?" Bluey, 3 Dec 2026. EXPLORATORY, after the 20:11 freeze (not for the BlueDot draft).
Each Gemma head = the DIRECTION of its mean write into the residual stream (gemma1 recordings' wmean: post-norm write, averaged over tokens, rejection condition,
replies 2-3). Question: do heads the connectome couples write in similar directions, opposite ones, or unrelated ones?
  cos_ij = cosine of the two heads' mean write vectors.  M_ij = connectome link change under rejection (same text), Mb_ij = link after neutral lines.
Caveat: Gemma's residual stream has a few huge "massive activation" dimensions; reported, and the test is repeated with the top 8 such dimensions removed."""
import os, sys, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/Users/macn/Documents/project_sprint/writeup"); import make_results_tables as T
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; NH, H = 1984, 32; cache = f"{R}/gemma_M_heads.npz"
nm = lambda i: f"L{i // H}H{i % H}"; nid = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
if os.path.exists(cache): z = np.load(cache); M, Mb, top, share = z["M"], z["Mb"], list(z["top"]), dict(zip(z["top"], z["share"]))
else:
    _, G = T.gemma(); M, Mb = G["M"][:NH, :NH].astype(np.float32), G["Mb"][:NH, :NH].astype(np.float32); top = G["top"]; share = G["share"]
    np.savez(cache, M=M, Mb=Mb, top=np.array(top), share=np.array([share[i] for i in top]))
W = np.mean([np.load(f"{R}/gemma1/gm__gemma__{c}.npz")["wmean"].astype(np.float32).mean(0) for c in ("t1_rej", "t2_rej")], 0)   # (1984, 5376)
out = []; P = lambda s="": (print(s, flush=True), out.append(s))
P("HEADS IN GEMMA'S OWN LATENT SPACE (mean write directions) vs THE CONNECTOME. EXPLORATORY, post-freeze.")
dimshare = (W ** 2).sum(0) / (W ** 2).sum(); big = np.argsort(-dimshare)[:8]
P(f"   massive dimensions: the top 8 residual dims hold {dimshare[big].sum():.0%} of all heads' squared write ({', '.join(f'd{d} {dimshare[d]:.0%}' for d in big[:4])}, ...)")
iu = np.triu_indices(NH, 1); same = (iu[0] // H) == (iu[1] // H)
rk = lambda a: np.argsort(np.argsort(a)).astype(np.float32)
def test(Wx, lab):
    Wn = Wx / np.linalg.norm(Wx, axis=1, keepdims=True); C = Wn @ Wn.T; c = C[iu]; m = M[iu]; mb = Mb[iu]
    P(f"\n   [{lab}] cosine of write directions: median {np.median(c):+.3f}, 1st-99th pct {np.percentile(c, 1):+.2f} to {np.percentile(c, 99):+.2f}")
    for name, sel in (("all pairs", np.ones_like(same)), ("different layers", ~same), ("same layer", same)):
        rc = rk(c[sel]); P(f"      {name:16} ({int(sel.sum()):>9,} pairs): Spearman(write cosine, link after NEUTRAL lines) {np.corrcoef(rc, rk(mb[sel]))[0, 1]:+.3f};"
                           f"  (write cosine, link CHANGE under rejection) {np.corrcoef(rc, rk(m[sel]))[0, 1]:+.3f}")
    for i in top[:20]:
        pass
    T_, L_ = [], []
    for i in top[:20]:
        row = M[i].copy(); row[i] = 0; o = np.argsort(-row); T_ += [C[i, j] for j in o[:30]]; L_ += [C[i, j] for j in o[::-1][:30]]
    rnd = C[np.random.default_rng(0).integers(0, NH, 20000), np.random.default_rng(1).integers(0, NH, 20000)]
    P(f"      top 20 hubs: mean write cosine with their 30 most-TIGHTENING partners {np.mean(T_):+.3f}, 30 most-LOOSENING {np.mean(L_):+.3f}, random pairs {np.mean(rnd):+.3f}")
    return Wn, C
Wn, C = test(W, "raw")
Wk = W.copy(); Wk[:, big] = 0; Wn2, C2 = test(Wk, "top 8 massive dims removed")
a, b = nid("L28H6"), nid("L30H14"); P(f"\n   L28H6 vs L30H14 write cosine: raw {C[a, b]:+.3f}, massive dims removed {C2[a, b]:+.3f}")
# picture: PCA of the write directions (massive dims removed), the top changed links drawn
X = Wn2 - Wn2.mean(0); U, S, Vt = np.linalg.svd(X, full_matrices=False); XY = X @ Vt[:2].T; ev = S[:2] ** 2 / (S ** 2).sum()
fig, ax = plt.subplots(figsize=(10, 9), facecolor="#fcfcfb"); ax.set_facecolor("#fcfcfb")
pairs = sorted(((abs(M[i, j]), i, j) for i in top for j in np.argsort(-np.abs(M[i]))[:12] if j != i), reverse=True)[:220]
for v, i, j in pairs: ax.plot(XY[[i, j], 0], XY[[i, j], 1], color="#e34948" if M[i, j] > 0 else "#2a78d6", lw=0.4 + 3 * v, alpha=0.45, zorder=2)
sc = ax.scatter(XY[:, 0], XY[:, 1], c=np.arange(NH) // H, cmap="Greys", vmin=-20, vmax=70, s=7, lw=0, zorder=1)
for i in top:
    ax.scatter(*XY[i], s=60, color="#e34948" if share[i] > 0.5 else "#2a78d6", edgecolors="white", linewidths=0.8, zorder=4)
for s in ("L30H14", "L50H1", "L51H10", "L41H21", "L28H6", "L28H15", "L28H27"):
    i = nid(s); ax.annotate(s, XY[i], xytext=(6, 4), textcoords="offset points", fontsize=8.5, zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="#fcfcfb", ec="none", alpha=0.8))
ax.set_xlabel(f"write direction, axis 1 ({ev[0]:.0%} of the spread)", color="#5a6577"); ax.set_ylabel(f"axis 2 ({ev[1]:.0%})", color="#5a6577")
ax.set_title("Gemma's heads placed by the direction they write in (dots; darker = later layer)\nlines: the 220 biggest connectome changes of the top 20 hubs; red = move together more under rejection, blue = less", fontsize=10.5)
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(colors="#5a6577", length=0)
f = "/Users/macn/Documents/project_sprint/writeup/figure_folder/latent_writes_gemma.png"; fig.savefig(f, dpi=160, bbox_inches="tight", facecolor="#fcfcfb"); plt.close(fig)
P(f"\n   picture: {f}  (PCA of write directions, massive dims removed; axes hold {ev[0]:.0%} and {ev[1]:.0%} of the spread)")
open(f"{R}/report_latent_writes_gemma.txt", "w").write("\n".join(out) + "\n")
