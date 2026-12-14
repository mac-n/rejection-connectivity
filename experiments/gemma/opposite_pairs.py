"""opposite_pairs.py: the general test (Niamh 19:17 "i actually would love to see that general test"). Bluey, 3 Dec 2026. EXPLORATORY. Prediction in WRITEUP_INTERVIEW.md 19:18.
Do pairs of heads that write OPPOSITE things on the failure/blame features tighten more under rejection than pairs that write the same thing?
160 read heads (layers 26-30). s_i = head i's push on the five failure features under rejection (job 4, direct path). For every pair: link change M (rejection minus
neutral lines, same text, replies 2-3) and product s_i*s_j (negative = opposite writers). Null: shuffle the scores across heads (keeps each head's links intact).
Control: 300 random sets of 5 SAE features in place of the failure five. Leave-one-out: drop L30H14."""
import sys, os, numpy as np
sys.path.insert(0, "/Users/macn/Documents/project_sprint/writeup"); import make_results_tables as mrt
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; NH, N, H = 1984, 2046, 32; nid = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
cache = f"{R}/gemma_M_read160.npz"
Z = {c: np.load(f"{R}/sae_ic/sae_ic__{c}.npz", allow_pickle=True) for c in ("t1_rej", "t2_rej")}
hs = [str(h) for h in Z["t1_rej"]["heads"]]; ids = [nid(h) for h in hs]; A = sum(Z[c]["attr"].astype(np.float32).mean(0) for c in Z) / 2   # (160, F)
if os.path.exists(cache): Ms = np.load(cache)["M"]
else:
    net = mrt.network(lambda c: f"{R}/gemma1/gm__gemma__{c}.npz", NH, N, H); Ms = net["M"][np.ix_(ids, ids)]; np.savez(cache, M=Ms, heads=np.array(hs))
iu = np.triu_indices(160, 1); m = Ms[iu]; rkm = np.argsort(np.argsort(m)).astype(float)
def stat(s, keep=None):
    p = (s[:, None] * s[None, :])[iu]; k = np.ones_like(m, bool) if keep is None else keep
    rp = np.argsort(np.argsort(p[k])).astype(float); rm = np.argsort(np.argsort(m[k])).astype(float); return np.corrcoef(rm, rp)[0, 1], m[k][p[k] < 0].mean() - m[k][p[k] > 0].mean()
FE = [17064, 10492, 16558, 5086, 25821]; s = A[:, FE].mean(1)
out = []; P = lambda x="": (print(x, flush=True), out.append(x))
rng = np.random.default_rng(0); r0, d0 = stat(s); null = np.array([stat(rng.permutation(s))[0] for _ in range(2000)])
P("OPPOSITE WRITERS TEST (Gemma 3 27B, 160 heads in layers 26-30, 12,720 pairs). EXPLORATORY. Prediction written 19:18.")
P(f"   failure five: Spearman(link change, s_i*s_j) = {r0:+.3f}  (negative = opposite writers tighten);  mean link change opposite-sign minus same-sign pairs {d0:+.4f}")
P(f"      shuffle-the-scores null: 95% range {np.percentile(null, 2.5):+.3f} to {np.percentile(null, 97.5):+.3f}; p (as or more negative) = {np.mean(null <= r0):.4f}")
k30 = hs.index("L30H14"); keep = (iu[0] != k30) & (iu[1] != k30); r1, d1 = stat(s, keep)
null1 = np.array([stat(rng.permutation(s), keep)[0] for _ in range(2000)])
P(f"   without L30H14: {r1:+.3f} (null 95% {np.percentile(null1, 2.5):+.3f} to {np.percentile(null1, 97.5):+.3f}; p = {np.mean(null1 <= r1):.4f}); opposite minus same {d1:+.4f}")
strong = np.abs(s) >= np.percentile(np.abs(s), 75); ks = strong[iu[0]] & strong[iu[1]]; r2, d2 = stat(s, ks)
P(f"   only the strongest quarter of writers (|s| top 25%, {int(ks.sum())} pairs): {r2:+.3f}; opposite minus same {d2:+.4f}")
dense = np.where((A != 0).mean(0) > 0)[0]; act = np.abs(A).mean(0); pool = dense[act[dense] > np.percentile(act[dense], 50)]
rr = np.array([stat(A[:, rng.choice(pool, 5, replace=False)].mean(1))[0] for _ in range(300)])
P(f"   CONTROL, 300 random sets of 5 features (from the busier half): Spearman median {np.median(rr):+.3f}, 5th-95th pct {np.percentile(rr, 5):+.3f} to {np.percentile(rr, 95):+.3f};"
  f" failure five more negative than {np.mean(rr > r0):.0%} of them")
open(f"{R}/report_opposite_pairs.txt", "w").write("\n".join(out) + "\n")
