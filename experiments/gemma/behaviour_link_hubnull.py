"""behaviour_link_hubnull.py: what hub scores and their odd/even agreement look like when there is NO effect (advisor's check, 3 Dec 13:20). Mac only.
(1) Gemma behaviour link: the same within-scenario shuffles as behaviour_link.py TEST 1; per shuffle, every node's hub score of the group difference and the odd/even hub r.
(2) Gemma rejection effect (SWAP, 70 conversations): random sign-flips of each conversation's difference (the null of the paired test); odd/even hub r under that null,
    as a baseline for the +0.96 quoted for the real effect."""
import sys, os, json, gc, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = ["x"]
import importlib.util
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "behaviour_link.py")).read().split("# ---------------- GEMMA")[0]; exec(src)   # the same helper functions, no analysis run
gm = json.load(open(f"{R}/gemma1/gm_meta.json")); NL, H = gm["layers"], gm["heads"]; NH = NL * H; N = NH + NL; nmg = lambda i: f"L{i // H}H{i % H}" if i < NH else f"MLP{i - NH}"
gp = lambda c: f"{R}/gemma1/gm__gemma__{c}.npz"; eff = effects(gp, (1, 2)); us, y = labels("gemma", sorted(eff), (1, 2)); st = strata(us)
Dall = np.stack([eff[u] for u in sorted(eff)]); D = np.stack([eff[u] for u in us]); del eff; gc.collect()
Dc = D.astype(np.float64)
for s in np.unique(st): ix = st == s; Dc[ix] -= Dc[ix].mean(0)
Dc = Dc.astype(np.float32); n = len(Dc); ix = np.arange(n)
def hubs(yy):
    d = Dc[yy].mean(0, dtype=np.float64) - Dc[~yy].mean(0, dtype=np.float64); h, _ = cc.hub(d.astype(np.float32), N); hh = []
    for k in (ix[0::2], ix[1::2]):
        yk = yy[k]; dk = Dc[k][yk].mean(0, dtype=np.float64) - Dc[k][~yk].mean(0, dtype=np.float64); hh.append(cc.hub(dk.astype(np.float32), N)[0])
    return h, float(np.corrcoef(*hh)[0, 1])
h0, r0 = hubs(y); rng = np.random.default_rng(5); NP = 200; Hn, Rn = [], []
for p in range(NP):
    h, r = hubs(perm_within(y, st, rng)); Hn.append(h); Rn.append(r)
Hn = np.array(Hn); mx = Hn.max(1); top = np.argsort(-h0)[:10]
print(f"(1) BEHAVIOUR LINK, Gemma, {y.sum()} vs {(~y).sum()}: odd/even hub r real {r0:+.2f}; under {NP} within-scenario shuffles: mean {np.mean(Rn):+.2f}, 95th pct {np.quantile(Rn, 0.95):+.2f}")
print(f"    top hub real {nmg(top[0])} {h0[top[0]]:.3f}; the largest hub score in a shuffle (any node): median {np.median(mx):.3f}, 95th pct {np.quantile(mx, 0.95):.3f}")
print("    real top 10, with each node's own shuffle 95th pct: " + ", ".join(f"{nmg(i)} {h0[i]:.3f} (null {np.quantile(Hn[:, i], 0.95):.3f})" for i in top))
print(f"    how often the same early-layer heads top the shuffles: share of shuffles whose top-10 includes L4H6: {np.mean([4 * 32 + 6 in np.argsort(-h)[:10] for h in Hn]):.0%}")
del Hn; gc.collect()
n2 = len(Dall); ix2 = np.arange(n2); rng = np.random.default_rng(6)
def hr(s):
    hh = [cc.hub((Dall[k] * s[k, None]).mean(0, dtype=np.float64).astype(np.float32), N)[0] for k in (ix2[0::2], ix2[1::2])]; return float(np.corrcoef(*hh)[0, 1])
real = hr(np.ones(n2)); Rs = [hr(rng.choice([-1.0, 1.0], n2)) for _ in range(100)]
print(f"(2) REJECTION EFFECT, Gemma SWAP, {n2} conversations: odd/even hub r real {real:+.2f}; under 100 random sign-flips (no effect): mean {np.mean(Rs):+.2f}, 95th pct {np.quantile(Rs, 0.95):+.2f}")
