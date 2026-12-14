"""connectome_core.py: Niamh's connectome maths, written so it works for a model of any size. Bluey, 29 Nov 2026.
The SAME method as experiments/gnh/gnh_connectome.py (which is left untouched and stays the reference): per item z-score each node over the scored tokens,
regress out the global signal, z-score again, Pearson over tokens; effects are paired differences; size = RMS over edges; null = sign-flip over the paired
units; split-half = odd against even units; hub score = RMS of the mean effect over a node's edges.
What is different is only bookkeeping, so that a 32B model (about 2,600 nodes, 3.4 million edges) fits in the Mac's memory:
  - float32 edges instead of float64;
  - the sign-flip null is computed from the small (units x units) matrix D D^T instead of forming (permutations x edges): for a sign vector s,
    RMS over edges of (s D / n) = sqrt(s G s / (n^2 E)) with G = D D^T. This is the same number, not an approximation.
`python connectome_core.py` re-derives the published-method numbers for the 72 OLMo conversations and compares them with the 23 Nov report."""
import numpy as np


_IU = {}
def _iu(N):                                    # the upper-triangle index, made once per model size
    if N not in _IU: _IU[N] = np.triu_indices(N, 1)
    return _IU[N]


def edges(X, raw=False):
    """X: tokens x nodes (one item). Returns the upper-triangle correlation vector, float32."""
    X = X.astype(np.float64); Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
    if not raw:
        g = Z.mean(1, keepdims=True); g = (g - g.mean(0)) / (g.std(0) + 1e-8)
        Z = Z - (Z * g).mean(0) * g; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    R = Z.T @ Z / len(Z); return R[_iu(X.shape[1])].astype(np.float32)


def paired(D, perms=2000, rng=None):
    """D: units x edges, paired differences. Returns size, null (95th percentile), ratio, split-half r. Same definitions as gnh_connectome.paired."""
    rng = rng or np.random.default_rng(0); n, E = D.shape; m = D.mean(0, dtype=np.float64); obs = float(np.sqrt(np.mean(m ** 2)))
    S = rng.choice([-1.0, 1.0], size=(perms, n)); G = (D.astype(np.float64) @ D.astype(np.float64).T) if E <= 2_000_000 else gram(D)
    null = np.sqrt(np.einsum("pi,ij,pj->p", S, G, S) / (n * n * E)); q = float(np.quantile(null, 0.95))
    rel = float(np.corrcoef(D[0::2].mean(0, dtype=np.float64), D[1::2].mean(0, dtype=np.float64))[0, 1]); return obs, q, obs / q, rel


def gram(D, step=400_000):
    G = np.zeros((len(D), len(D)))
    for k in range(0, D.shape[1], step):
        B = D[:, k:k + step].astype(np.float64); G += B @ B.T
    return G


def deb(D):
    return float(np.sqrt(max(0.0, np.mean(D[0::2].mean(0, dtype=np.float64) * D[1::2].mean(0, dtype=np.float64)))))


def hub(v, N):
    """mean-effect edge vector -> per-node RMS over its N-1 edges, and the full symmetric matrix."""
    M = np.zeros((N, N), np.float32); M[_iu(N)] = v; M = M + M.T; return np.sqrt((M.astype(np.float64) ** 2).sum(1) / (N - 1)), M


fmt = lambda r: f"size {r[0]:.4f}, null {r[1]:.4f}, ratio {r[2]:.2f}, split-half {r[3]:+.2f} -> {'RELIABLE' if r[2] > 1 and r[3] >= 0.5 else 'not reliable'}"

if __name__ == "__main__":                      # the check Niamh's numbers must pass before this file is used for anything new
    import re
    d = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gnhr72"; rep = open("/Users/macn/Documents/project_sprint/experiments/rej2/out/gnh_report_connectome_72conv.txt").read()
    def E(tag, cond):
        z = np.load(f"{d}/gr__{tag}__{cond}.npz", allow_pickle=True); return {str(u): edges(z["act"][k]) for k, u in enumerate(z["units"])}
    def conv(tag, kind):
        a, b = E(tag, f"t1_{kind}"), E(tag, f"t2_{kind}"); return {u: (a[u] + b[u]) / 2 for u in a if u in b}
    rng = np.random.default_rng(0); ok = True                               # gnh_connectome draws its sign-flips from one generator, in this order
    for tag, lab in (("dpo", "BEFORE RL"), ("final", "AFTER RL")):
        r, s = conv(tag, "rej"), conv(tag, "rejswap"); us = sorted(u for u in r if u in s); D = np.stack([r[u] - s[u] for u in us]); mine = fmt(paired(D, rng=rng))
        n_, x = conv(tag, "neu"), None; un = sorted(u for u in r if u in n_); paired(np.stack([r[u] - n_[u] for u in un]), rng=rng)         # the script's 2nd and 3rd draws (NATURAL, FLOOR),
        f0, f1 = E(tag, "t0_rej"), E(tag, "t0_neu"); uf = sorted(u for u in f0 if u in f1); paired(np.stack([f0[u] - f1[u] for u in uf]), rng=rng)   # made so the generator stays in step
        theirs = re.search(rf"=== {lab}: does rejection.*?\n\s+SWAP\s+\(same text\):\s+(.*)", rep).group(1).strip(); h, _ = hub(D.mean(0), 1056); top = [f"L{i // 32}H{i % 32} {h[i]:.3f}" for i in np.argsort(-h)[:3]]
        same = mine == theirs; ok &= same; print(f"{lab} SWAP\n   this file : {mine}\n   23 Nov    : {theirs}\n   identical : {same}   top hubs here: {top}")
    print("\nREPRODUCES THE 72-CONVERSATION REPORT EXACTLY" if ok else "\nDOES NOT MATCH: do not use this file until it does")
