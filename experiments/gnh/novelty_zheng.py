"""novelty_zheng.py: the closest method in the literature by its maths, run on our recordings. Bluey, 29 Nov 2026. Mac only. EXPLORATORY.
For Niamh's session 2 commitment: "Test the closest similar method from the literature to check if methodological novelty."

THEIR METHOD (Zheng et al. 2025, "Probing Neural Topology of Large Language Models", arXiv:2506.01042), as the paper states it:
  - one Pearson correlation matrix per text, between activation time series across tokens (theirs: neurons; no global-signal regression);
  - average the matrices over texts; "hub" units are those "with the highest degree" in that average.
NOT THEIR EXACT METHOD, and why (each is a choice made here, marked so it can be found):
  # STAND-IN 1: units are our 1,024 attention heads (size of each head's output per token), not MLP neurons. We have no neuron recordings for the 72 conversations.
  # STAND-IN 2: the paper's text does not say whether "degree" is weighted or counted after thresholding, or signed or absolute. Their code had not
  #             downloaded when this was written (slow train wifi), so BOTH are computed: strength = sum of |r|; count = edges among the strongest 10% by |r|.
  # EXTENSION (Bluey's, not in their paper): they never compare conditions. "Summarise, then subtract" = each head's degree under rejection minus its
  #             degree under the neutral swap, paired by conversation. Niamh's method is the other order: subtract edge by edge, then summarise (hub score).

WHAT EACH OUTCOME WOULD MEAN (written before the first run):
  A. Their own ranking (degree inside the rejection reading) puts L16H21 / L16H23 near the top: these are simply the best-connected heads in general,
     and a known method already points at them.
  B. A is false but the degree DIFFERENCE finds them, reliably: the contrast between conditions is what matters, and a simpler node-level summary is enough
     to find the heads. Niamh's edge-level method would then add the partners (who they change with), not the heads themselves.
  C. Neither finds them, or the degree difference is not reliable: finding them needs the edge-by-edge subtraction. (A head whose links rearrange, some up
     and some down, keeps the same degree.)
  python novelty_zheng.py [--dir .../out/gnhr72]"""
import argparse, numpy as np, os
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="/Users/macn/Documents/project_sprint/experiments/rej2/out/gnhr72"); ap.add_argument("--perms", type=int, default=2000); ap.add_argument("--density", type=float, default=0.10)
A = ap.parse_args(); NH = 1024; N = 1056; rng = np.random.default_rng(0); out = []; P = lambda s="": (print(s, flush=True), out.append(s))
nm = lambda i: f"L{i // 32}H{i % 32}"; HUBS = {"L16H21": 16 * 32 + 21, "L16H23": 16 * 32 + 23}; IUH = np.triu_indices(NH, 1); IU = np.triu_indices(N, 1)
rank_of = lambda v: {int(i): k + 1 for k, i in enumerate(np.argsort(-v))}


def load(tag, cond):
    z = np.load(f"{A.dir}/gr__{tag}__{cond}.npz", allow_pickle=True); return z["act"].astype(np.float64), [str(u) for u in z["units"]]


def raw_corr(X):                                # X: tokens x heads -> heads x heads Pearson, no global-signal regression (as Zheng)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8); return Z.T @ Z / len(Z)


def niamh_edges(X):                             # exactly the published pipeline in gnh_connectome.py, for one item, all 1,056 nodes
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8); g = Z.mean(1, keepdims=True); g = (g - g.mean(0)) / (g.std(0) + 1e-8)
    Z = Z - (Z * g).mean(0) * g; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8); return (Z.T @ Z / len(Z))[IU]


def per_conv(tag, kind):
    """per conversation (mean of replies 2 and 3): Zheng strength, Zheng count-degree, summed raw matrix; and Niamh's edge vector."""
    res = {}
    for turn in ("t1", "t2"):
        X, us = load(tag, f"{turn}_{kind}")
        for k, u in enumerate(us):
            R = raw_corr(X[k][:, :NH]); np.fill_diagonal(R, 0.0); a = np.abs(R)
            thr = np.quantile(a[IUH], 1 - A.density); res.setdefault(u, []).append((a.sum(1), (a >= thr).sum(1).astype(float), R, niamh_edges(X[k])))
    return {u: tuple(sum(x[i] for x in v) / 2 for i in range(4)) for u, v in res.items() if len(v) == 2}


def checks(D):                                  # D: conversations x heads, paired differences. Same checks as the connectome script.
    n = len(D); obs = float(np.sqrt(np.mean(D.mean(0) ** 2))); S = rng.choice([-1.0, 1.0], size=(A.perms, n)); null = np.sqrt(np.mean(((S @ D) / n) ** 2, 1))
    q = float(np.quantile(null, 0.95)); rel = float(np.corrcoef(D[0::2].mean(0), D[1::2].mean(0))[0, 1]); return f"size {obs:.4f}, null {q:.4f}, ratio {obs / q:.2f}, split-half {rel:+.2f} -> {'RELIABLE' if obs / q > 1 and rel >= 0.5 else 'not reliable'}"


def spear(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])


P(f"Zheng-style graph (closest by maths) on our recordings. Recordings: {A.dir}. EXPLORATORY. Heads only (1,024). Count-degree keeps the strongest {A.density:.0%} of links.\n")
for tag, lab in (("dpo", "BEFORE RL"), ("final", "AFTER RL")):
    rej, swp = per_conv(tag, "rej"), per_conv(tag, "rejswap"); us = sorted(u for u in rej if u in swp); n = len(us)
    P(f"=== {lab} (n = {n} conversations)")
    # Niamh's hub score, recomputed here with her own pipeline, heads only, as the reference
    De = np.stack([rej[u][3] - swp[u][3] for u in us]); M = np.zeros((N, N)); M[IU] = De.mean(0); M = M + M.T; hub = np.sqrt((M ** 2).sum(1) / (N - 1))[:NH]; rh = rank_of(hub)
    P("   Niamh's hub score (reference): " + ", ".join(f"{k} rank {rh[i]}" for k, i in HUBS.items()) + "; top 8: " + ", ".join(nm(i) for i in np.argsort(-hub)[:8]))
    # 1. NATIVE: their ranking, inside the rejection reading only
    Rbar = sum(rej[u][2] for u in us) / n; a = np.abs(Rbar); stren = a.sum(1); cnt = (a >= np.quantile(a[IUH], 1 - A.density)).sum(1).astype(float)
    for name, v in (("strength (sum of |r|)", stren), (f"count (top {A.density:.0%} links)", cnt)):
        r = rank_of(v); top50 = set(np.argsort(-v)[:50].tolist())
        P(f"   1. THEIR WAY, rejection reading, degree = {name}: " + ", ".join(f"{k} rank {r[i]} of 1024" for k, i in HUBS.items()) + f"; their top 8 hubs: " + ", ".join(nm(i) for i in np.argsort(-v)[:8]))
        P(f"      overlap of their top 50 with Niamh's top 50: {len(top50 & set(np.argsort(-hub)[:50].tolist()))} of 50; rank agreement over all heads (Spearman): {spear(v, hub):+.2f}")
    # 2. EXTENSION: summarise, then subtract (paired by conversation)
    for name, j in (("strength", 0), ("count", 1)):
        D = np.stack([rej[u][j] - swp[u][j] for u in us]); m = D.mean(0); r = rank_of(np.abs(m)); top50 = set(np.argsort(-np.abs(m))[:50].tolist())
        P(f"   2. SUMMARISE THEN SUBTRACT (Bluey's extension), degree = {name}: {checks(D)}")
        P("      " + ", ".join(f"{k} rank {r[i]} of 1024 (change {m[i]:+.2f})" for k, i in HUBS.items()) + "; top 8 by |change|: " + ", ".join(f"{nm(i)} {m[i]:+.2f}" for i in np.argsort(-np.abs(m))[:8]))
        P(f"      overlap of this top 50 with Niamh's top 50: {len(top50 & set(np.argsort(-hub)[:50].tolist()))} of 50; rank agreement over all heads (Spearman): {spear(np.abs(m), hub):+.2f}")
    np.savez(os.path.join(os.path.dirname(A.dir), f"novelty_zheng_{tag}.npz"), hub=hub, strength_rej=stren, count_rej=cnt, units=np.array(us))
    P("")
open(os.path.join(os.path.dirname(A.dir), "novelty_zheng_report.txt"), "w").write("\n".join(out) + "\n")
