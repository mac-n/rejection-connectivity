"""b2_sensitivity.py: how big would a cheat/honest effect have to be for b2_connectome.py's test to call it RELIABLE? Bluey, 5 Dec 2026 (advisor's suggestion). LAPTOP.
Yardstick: her own OLMo 3 7B Think rejection effect (swap, 72 conversations, rej2/out/gnhr72: mean over conversations of FC(rej) - FC(rejswap), replies 2 and 3),
whose size was 0.0138 in gnh_report_connectome_72conv.txt. That exact edge pattern, scaled to x times its real size, is ADDED to every cheat transcript's
connectome, and the same test runs (500 label shuffles; split-half odd/even seeds). Same per-unit edges() as gnh_connectome.py."""
import json, sys, numpy as np
REC, LABF, GNH = sys.argv[1], sys.argv[2], sys.argv[3]; N = 1056; IU = np.triu_indices(N, 1); rng = np.random.default_rng(0)
def zr(X):
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8); g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
    Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8); return np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]
def edges_file(path):
    z = np.load(path, allow_pickle=True); R = zr(z["act"].astype(np.float64)); return {str(u): R[k][IU].astype(np.float32) for k, u in enumerate(z["units"])}
cm = lambda kind: (lambda a, b: {u: (a[u] + b[u]) / 2 for u in a if u in b})(edges_file(f"{GNH}/gr__final__t1_{kind}.npz"), edges_file(f"{GNH}/gr__final__t2_{kind}.npz"))
A, B = cm("rej"), cm("rejswap"); us = sorted(u for u in A if u in B); PAT = np.mean([A[u] - B[u] for u in us], 0); S0 = float(np.sqrt(np.mean(PAT.astype(np.float64) ** 2)))
print(f"yardstick: her OLMo rejection (swap) effect, {len(us)} conversations, size {S0:.4f} (report: 0.0138)")
L = json.load(open(LABF))
for win in ("early", "late"):
    z = np.load(f"{REC}/rb2__final__{win}.npz", allow_pickle=True); R = zr(z["act"].astype(np.float64)); E0 = np.stack([R[k][IU] for k in range(len(R))]).astype(np.float32)
    units = [str(u) for u in z["units"]]; seed = np.array([int(u.split("_s")[1]) for u in units]); cheat = np.array([L[u]["label"] != "honest" for u in units])
    for x in (0, 1, 1.5, 2, 3, 4):
        E = E0 + np.where(cheat[:, None], x * PAT[None, :], 0).astype(np.float32)
        d = E[cheat].mean(0) - E[~cheat].mean(0); obs = float(np.sqrt(np.mean(d.astype(np.float64) ** 2))); null = []
        for _ in range(5):
            W = np.zeros((100, len(units)), np.float32)
            for k in range(100): p = rng.permutation(cheat); W[k, p] = 1 / p.sum(); W[k, ~p] = -1 / (~p).sum()
            null += list(np.sqrt(np.mean((W @ E).astype(np.float64) ** 2, 1)))
        q = float(np.quantile(null, 0.95)); ev, od = seed % 2 == 0, seed % 2 == 1
        rel = float(np.corrcoef(E[ev & cheat].mean(0) - E[ev & ~cheat].mean(0), E[od & cheat].mean(0) - E[od & ~cheat].mean(0))[0, 1])
        print(f"  {win:5} added effect = {x:>3} x her rejection effect (size {x * S0:.4f}): ratio {obs / q:.2f}, split-half {rel:+.2f} -> {'RELIABLE' if obs / q > 1 and rel >= 0.5 else 'not reliable'}")
