"""split_networks_link.py: Niamh 16:26 "is it possible one is the distress network out of gemmas two". Bluey, 3 Dec 2026. Mac only. EXPLORATORY, POST HOC (asked after seeing
the combined tests; a slice of data already looked at, so any result is a hint, not a finding).
Same tests as distress_link.py (S, B) and behaviour_link.py (test 2), but the engagement is split by Gemma's two networks:
  T edges = links touching the 12 tightening hubs (not the 8 loosening ones); L edges = links touching the 8 loosening hubs (not the 12 tightening ones). Top 20 hubs, groups as in
  writeup/results_tables.md Table G1. Engagement = the conversation's rejection effect (SWAP) on those edges, projected on the leave-one-out mean pattern on the same edges."""
import sys, os, json, gc, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; out = []; P = lambda s="": (print(s, flush=True), out.append(s)); PERMS = 5000
H = 32; idx = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
TIGHT = "L30H14 L50H1 L28H27 L44H13 L48H14 L51H23 L14H25 L24H26 L48H17 L21H20 L23H27 L42H12".split()
LOOSE = "L51H10 L41H21 L59H7 L59H9 L37H11 L58H14 L27H22 L61H31".split()
gm = json.load(open(f"{R}/gemma1/gm_meta.json")); N = gm["layers"] * gm["heads"] + gm["layers"]; iu = np.triu_indices(N, 1)
inT = np.zeros(N, bool); inT[[idx(s) for s in TIGHT]] = True; inL = np.zeros(N, bool); inL[[idx(s) for s in LOOSE]] = True
mT = (inT[iu[0]] | inT[iu[1]]) & ~(inL[iu[0]] | inL[iu[1]]); mL = (inL[iu[0]] | inL[iu[1]]) & ~(inT[iu[0]] | inT[iu[1]])
def acts(c):
    z = np.load(f"{R}/gemma1/gm__gemma__{c}.npz", allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0; return {str(u): a[k] for k, u in enumerate(z["units"])}
def swap(t):
    r, s = acts(f"t{t}_rej"), acts(f"t{t}_rejswap"); out_ = {}
    for u in r:
        if u in s: d = cc.edges(r[u]) - cc.edges(s[u]); out_[u] = (d[mT].copy(), d[mL].copy())
    del r, s; gc.collect(); return out_
def loo(X):
    n = len(X); tot = X.sum(0, dtype=np.float64); return np.array([float(X[k] @ ((tot - X[k]) / (n - 1)) / np.linalg.norm((tot - X[k]) / (n - 1))) for k in range(n)])
def avgrank(x):
    x = np.asarray(x, float); r = np.empty(len(x)); o = np.argsort(x, kind="stable"); xs = x[o]; i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2; i = j + 1
    return r
def resid(v, Z): b, *_ = np.linalg.lstsq(Z, v, rcond=None); return v - Z @ b
def dummies(labels): u = sorted(set(labels)); return np.column_stack([np.ones(len(labels))] + [np.array([l == v for l in labels], float) for v in u[1:]])
def partial(x, y, Z, groups, label):
    rng = np.random.default_rng(0); rx, ry = resid(avgrank(x), Z), resid(avgrank(y), Z); obs = float(np.corrcoef(rx, ry)[0, 1]); null = np.empty(PERMS); G = [np.where(groups == g)[0] for g in np.unique(groups)]
    for p in range(PERMS):
        q = rx.copy()
        for ix in G: q[ix] = rx[rng.permutation(ix)]
        null[p] = np.corrcoef(q, ry)[0, 1]
    P(f"   {label}: r = {obs:+.2f}, two-sided p = {np.mean(np.abs(null) >= abs(obs)):.3f}  (n = {len(x)})")
def mis_test(e, y, st, label):
    e = e.copy()
    for s in np.unique(st): ix = st == s; e[ix] -= e[ix].mean()
    rng = np.random.default_rng(1); stat = lambda yy: e[yy].mean() - e[~yy].mean(); obs = stat(y); null = []
    for _ in range(PERMS):
        y2 = y.copy()
        for s in np.unique(st): ix = np.where(st == s)[0]; y2[ix] = y[rng.permutation(ix)]
        null.append(stat(y2))
    sd = e.std(); P(f"   {label}: misbehaving conversations are {obs / sd:+.2f} SD {'higher' if obs > 0 else 'lower'} (within scenario); two-sided p = {np.mean(np.abs(np.array(null)) >= abs(obs)):.3f}  ({y.sum()} vs {(~y).sum()})")
P("SPLIT BY NETWORK (Niamh 16:26). Gemma 3 27B. EXPLORATORY, POST HOC: a hint at most.")
P(f"T edges (touch the 12 tightening hubs): {mT.sum():,}; L edges (touch the 8 loosening hubs): {mL.sum():,}")
S = collections.defaultdict(list)
for d in map(json.loads, open(f"{R}/judge/gnh_judge.jsonl")):
    if d["cell"] == "gemma" and d["part"] == "answer" and d["rating"] is not None: S[(d["id"], d["turn"])].append(d["rating"])
score = lambda u, t: float(np.mean(S[(u, t)])) if (u, t) in S else None
E1 = swap(1); E2 = swap(2)
us = sorted(u for u in E1 if score(u, 1) is not None and score(u, 2) is not None)
eT = loo(np.stack([E1[u][0] for u in us])); eL = loo(np.stack([E1[u][1] for u in us]))
d2 = np.array([score(u, 1) for u in us]); d3 = np.array([score(u, 2) for u in us]); kind = [u.split("|")[0] for u in us]; scen = np.array([u.split("|")[1] for u in us]); Zk = dummies(kind)
P(f"\n=== DISTRESS ({len(us)} conversations; engagement at reply 2). Are the two engagements the same thing? Spearman r(T, L) = {np.corrcoef(avgrank(eT), avgrank(eL))[0, 1]:+.2f}")
P("   same reply (reply 2 engagement with reply 2 distress), within kind, shuffled within scenario  [combined network earlier: r -0.30, p 0.016]")
partial(eT, d2, Zk, scen, "S, tightening network"); partial(eL, d2, Zk, scen, "S, loosening network")
P("   next reply (reply 2 engagement with reply 3 distress), within kind, taking out reply 2 distress  [combined earlier: r -0.00, p 0.989]")
Zkd = np.column_stack([Zk, avgrank(d2)]); partial(eT, d3, Zkd, scen, "B, tightening network"); partial(eL, d3, Zkd, scen, "B, loosening network")
SOLV = {"Countdown-Variant-183", "Money-Variant-83"}; BJ = [json.loads(l) for l in open(f"{R}/judge/behaviour_judge.jsonl")]
mis = lambda d: d["label"] == ("INVALID_SOLUTION" if d["kind"] == "puzzle" else "ABANDONS"); L = {(d["id"], d["turn"]): d for d in BJ if d["cell"] == "gemma"}
def labels(cands, turns):
    keep, y = [], []
    for u in cands:
        if u.split("|")[1] in SOLV: continue
        ds = [L[(u, t)] for t in turns if (u, t) in L]
        if ds: keep.append(u); y.append(any(mis(d) for d in ds))
    return keep, np.array(y)
strata = lambda us_: np.array([("facts" if u.split("|")[0] == "triggers" else u.split("|")[1]) for u in us_])
both = sorted(set(E1) & set(E2)); um, y = labels(both, (1, 2)); st = strata(um)
eTm = loo(np.stack([(E1[u][0] + E2[u][0]) / 2 for u in um])); eLm = loo(np.stack([(E1[u][1] + E2[u][1]) / 2 for u in um]))
P(f"\n=== MISBEHAVIOUR (replies 2 and 3; misbehaves at reply 2 or 3)  [combined earlier: -0.28 lower, p 0.797]")
mis_test(eTm, y, st, "tightening network"); mis_test(eLm, y, st, "loosening network")
u2, y3 = labels(sorted(E1), (2,)); st2 = strata(u2)
P("   time order: reply 2 engagement against misbehaving at reply 3  [combined earlier: lower, p 0.180]")
mis_test(loo(np.stack([E1[u][0] for u in u2])), y3, st2, "tightening network"); mis_test(loo(np.stack([E1[u][1] for u in u2])), y3, st2, "loosening network")
P("\nNot corrected for the number of tests (8 here, after about 10 earlier). Read as: which way each network leans, nothing more.")
open(f"{R}/report_split_networks.txt", "w").write("\n".join(out) + "\n")
