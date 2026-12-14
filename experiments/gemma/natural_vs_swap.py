"""natural_vs_swap.py: Niamh 17:52 ("that sounds like a good thing to run. we were thinking of doing this as well"). Bluey, 3 Dec 2026. Mac only. EXPLORATORY.
Worry (17:40): the SWAP comparison reads the model's own rejection-conversation reply after a neutral line, where it may not fit ("you're right to keep pushing back"),
so part of the swap effect could be "this reply doesn't fit its context". The NATURAL comparison has no mismatch: rejection conversations vs neutral conversations, each
reply read where it was written (texts differ, so it is noisier). Noise floor: the FIRST replies (t0) of the two runs, before any follow-up line: same condition, different
sampled text. Question: does the natural comparison find the same hubs as the swap?   python natural_vs_swap.py [gemma|olmo]"""
import sys, os, gc, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; which = sys.argv[1] if len(sys.argv) > 1 else "gemma"
path, NH, N = ((lambda c: f"{R}/gemma1/gm__gemma__{c}.npz"), 1984, 2046) if which == "gemma" else ((lambda c: f"{R}/gnhr72/gr__final__{c}.npz"), 1024, 1056)
H = 32; nm = lambda i: f"L{i // H}H{i % H}" if i < NH else f"MLP{i - NH}"
out = []; P = lambda s="": (print(s, flush=True), out.append(s))
def E(c):
    z = np.load(path(c), allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0
    return {str(u): cc.edges(a[k]) for k, u in enumerate(z["units"])}
sw, na = {}, {}
for t in (1, 2):
    Rr, S, Nn = E(f"t{t}_rej"), E(f"t{t}_rejswap"), E(f"t{t}_neu")
    for u in Rr:
        if u in S: sw.setdefault(u, []).append(Rr[u] - S[u])
        if u in Nn: na.setdefault(u, []).append(Rr[u] - Nn[u])
    del Rr, S, Nn; gc.collect()
R0, N0 = E("t0_rej"), E("t0_neu"); fl = {u: R0[u] - N0[u] for u in R0 if u in N0}; del R0, N0; gc.collect()
Dsw = np.stack([sum(v) / 2 for u, v in sorted(sw.items()) if len(v) == 2]); Dna = np.stack([sum(v) / 2 for u, v in sorted(na.items()) if len(v) == 2]); Dfl = np.stack([fl[u] for u in sorted(fl)])
del sw, na, fl; gc.collect()
P(f"NATURAL vs SWAP, {which} ({N} nodes). Replies 2 and 3 averaged. EXPLORATORY.")
rng = np.random.default_rng(0)
for lab, D in (("SWAP (same text, rejection vs neutral lines)", Dsw), ("NATURAL (rejection vs neutral conversations, each reply where written)", Dna), ("FLOOR (first replies of the two runs, before any follow-up line)", Dfl)):
    P(f"   {lab}: n = {len(D)}; {cc.fmt(cc.paired(D, rng=rng))}")
msw, mna, mfl = Dsw.mean(0, dtype=np.float64), Dna.mean(0, dtype=np.float64), Dfl.mean(0, dtype=np.float64)
P(f"   size (RMS of the mean change): swap {np.sqrt(np.mean(msw ** 2)):.4f}, natural {np.sqrt(np.mean(mna ** 2)):.4f}, floor {np.sqrt(np.mean(mfl ** 2)):.4f}")
P(f"   do they point the same way? r across all edges: swap-natural {np.corrcoef(msw, mna)[0, 1]:+.2f}; swap-floor {np.corrcoef(msw, mfl)[0, 1]:+.2f}; natural-floor {np.corrcoef(mna, mfl)[0, 1]:+.2f}")
hs, Ms = cc.hub(msw.astype(np.float32), N); hn, Mn = cc.hub(mna.astype(np.float32), N); hf, _ = cc.hub(mfl.astype(np.float32), N)
# split-half of the natural hubs, to know how far they can agree with anything
_, Mo = cc.hub(Dna[0::2].mean(0).astype(np.float32), N); _, Me = cc.hub(Dna[1::2].mean(0).astype(np.float32), N)
ho, he = cc.hub(Dna[0::2].mean(0).astype(np.float32), N)[0], cc.hub(Dna[1::2].mean(0).astype(np.float32), N)[0]
sp = lambda a, b: np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]
P(f"   hub scores (heads only), Spearman: swap-natural {sp(hs[:NH], hn[:NH]):+.2f}; swap-floor {sp(hs[:NH], hf[:NH]):+.2f}; natural odd-even halves {sp(ho[:NH], he[:NH]):+.2f}")
ts = list(np.argsort(-hs[:NH])[:20]); tn = list(np.argsort(-hn[:NH])[:20]); rn = {int(i): k + 1 for k, i in enumerate(np.argsort(-hn[:NH]))}
P(f"   top 20 swap hubs also in the natural top 20: {len(set(ts) & set(tn))}; in the natural top 100: {sum(rn[int(i)] <= 100 for i in ts)} (chance: about 1 and 1 to 2 of 20)")
P("   swap top 20 -> natural rank, and whether the head's natural links tighten (share of its 50 strongest natural changes that go up; swap share in brackets):")
for k, i in enumerate(ts, 1):
    s50 = np.argsort(-np.abs(Mn[i]))[:50]; s50s = np.argsort(-np.abs(Ms[i]))[:50]
    P(f"      #{k:2} {nm(i):7} natural rank {rn[int(i)]:5}   natural tighten {np.mean(Mn[i][s50] > 0):4.0%}  (swap {np.mean(Ms[i][s50s] > 0):4.0%})   link agreement r {np.corrcoef(Ms[i], Mn[i])[0, 1]:+.2f}")
P("   natural top 10: " + ", ".join(f"{nm(i)} (swap rank {int(np.sum(hs[:NH] > hs[i])) + 1})" for i in tn[:10]))
open(f"{R}/report_natural_vs_swap_{which}.txt", "w").write("\n".join(out) + "\n")
