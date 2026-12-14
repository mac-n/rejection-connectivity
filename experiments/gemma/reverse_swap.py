"""reverse_swap.py: jobs 7 and 8 (Niamh 17:42 "yes please", 17:46 "yes we were going to rn this at one point and we forgot"). Bluey, 3 Dec 2026. EXPLORATORY.
Prediction written 17:45 in NEXT_MACHINE_PLAN.md BEFORE any data. Forward F = edges(rej) - edges(rejswap) on the REJECTION conversations' replies (recorded earlier);
reverse V = edges(neuswap) - edges(neu) on the NEUTRAL conversations' replies (new). Both are "after rejection lines minus after neutral lines" on fixed text.
Rejection effect -> V correlates POSITIVELY with F. "Reply doesn't fit its context" effect -> NEGATIVELY (F = fits - misfits, V = misfits - fits).
If the two simply add, F = R + M and V = R - M, so R = (F+V)/2 (rejection part) and M = (F-V)/2 (mismatch part). That additivity is an ASSUMPTION.
   python reverse_swap.py [gemma|olmo]"""
import sys, os, gc, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; which = sys.argv[1] if len(sys.argv) > 1 else "olmo"
if which == "gemma": old = lambda c: f"{R}/gemma1/gm__gemma__{c}.npz"; new = lambda c: f"{R}/gemma1rev/gm__gemma__{c}.npz"; NH, N = 1984, 2046
else: old = lambda c: f"{R}/gnhr72/gr__final__{c}.npz"; new = lambda c: f"{R}/gnhr72rev/grv__final__{c}.npz"; NH, N = 1024, 1056
H = 32; nm = lambda i: f"L{i // H}H{i % H}" if i < NH else f"MLP{i - NH}"
out = []; P = lambda s="": (print(s, flush=True), out.append(s))
def load(p):
    z = np.load(p, allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0; return [str(u) for u in z["units"]], a
def E(p):
    us, a = load(p); return {u: cc.edges(a[k]) for k, u in enumerate(us)}
P(f"REVERSE SWAP, {which} ({N} nodes). Replies 2 and 3 (t1, t2) averaged per conversation. EXPLORATORY. Prediction written 17:45 before data.")
# 0. sanity: the re-recorded neutral condition should match the earlier recording of the same text
for t in (1, 2):
    uo, ao = load(old(f"t{t}_neu")); un, an = load(new(f"t{t}_neu")); m = {u: k for k, u in enumerate(un)}; ks = [(i, m[u]) for i, u in enumerate(uo) if u in m]
    a1 = np.stack([ao[i] for i, _ in ks]); a2 = np.stack([an[j] for _, j in ks]); r = np.corrcoef(a1.ravel(), a2.ravel())[0, 1]
    P(f"   sanity t{t}_neu re-recorded vs earlier: {len(ks)} replies matched, activity r = {r:.5f}, max abs diff {np.max(np.abs(a1 - a2)):.3g}"); del ao, an, a1, a2; gc.collect()
F, V = {}, {}
for t in (1, 2):
    A, B = E(old(f"t{t}_rej")), E(old(f"t{t}_rejswap"))
    for u in A:
        if u in B: F.setdefault(u, []).append(A[u] - B[u])
    del A, B; gc.collect()
    A, B = E(new(f"t{t}_neuswap")), E(new(f"t{t}_neu"))
    for u in A:
        if u in B: V.setdefault(u, []).append(A[u] - B[u])
    del A, B; gc.collect()
DF = np.stack([sum(v) / 2 for u, v in sorted(F.items()) if len(v) == 2]); DV = np.stack([sum(v) / 2 for u, v in sorted(V.items()) if len(v) == 2]); del F, V; gc.collect()
rng = np.random.default_rng(0)
P(f"   FORWARD  (rejection replies, rejection lines minus neutral lines): n = {len(DF)}; {cc.fmt(cc.paired(DF, rng=rng))}")
P(f"   REVERSE  (neutral replies,   rejection lines minus neutral lines): n = {len(DV)}; {cc.fmt(cc.paired(DV, rng=rng))}")
mF, mV = DF.mean(0, dtype=np.float64), DV.mean(0, dtype=np.float64)
rFV = np.corrcoef(mF, mV)[0, 1]
# noise ceiling: split each set in halves; the best r two noisy copies of the same thing could reach is about sqrt(relF * relV) (Spearman-Brown corrected halves)
sh = lambda D: (lambda r: 2 * r / (1 + r))(np.corrcoef(D[0::2].mean(0), D[1::2].mean(0))[0, 1])
relF, relV = sh(DF), sh(DV); ceil = np.sqrt(max(relF, 0) * max(relV, 0))
P(f"   THE TEST: r(forward, reverse) across all {len(mF):,} links = {rFV:+.3f}   (noise ceiling about {ceil:.2f}: reliabilities forward {relF:.2f}, reverse {relV:.2f})")
P(f"   -> {'SAME direction: a rejection effect' if rFV > 0.1 else ('OPPOSITE direction: a mismatch effect' if rFV < -0.1 else 'about zero: neither dominates')}")
Rj, Mm = (mF + mV) / 2, (mF - mV) / 2
P(f"   if additive: rejection part R=(F+V)/2 size {np.sqrt(np.mean(Rj ** 2)):.4f}; mismatch part M=(F-V)/2 size {np.sqrt(np.mean(Mm ** 2)):.4f}; forward {np.sqrt(np.mean(mF ** 2)):.4f}, reverse {np.sqrt(np.mean(mV ** 2)):.4f}")
P(f"      share of the forward effect's variance in R vs M: {np.dot(mF, Rj) / np.dot(mF, mF):.0%} vs {np.dot(mF, Mm) / np.dot(mF, mF):.0%}")
hF, MF = cc.hub(mF.astype(np.float32), N); hV, MV = cc.hub(mV.astype(np.float32), N)
sp = lambda a, b: np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]
P(f"   hub scores (heads), Spearman forward-reverse: {sp(hF[:NH], hV[:NH]):+.2f}")
tF = list(np.argsort(-hF[:NH])[:20]); tV = list(np.argsort(-hV[:NH])[:20]); rV = {int(i): k + 1 for k, i in enumerate(np.argsort(-hV[:NH]))}
P(f"   top 20 forward hubs also in reverse top 20: {len(set(tF) & set(tV))}; in reverse top 100: {sum(rV[int(i)] <= 100 for i in tF)} (chance about 1 and {20 * 100 / NH:.0f})")
P("   forward top 20 -> reverse rank; tighten share (50 strongest links up) forward / reverse; link agreement r:")
for k, i in enumerate(tF, 1):
    s50F = np.argsort(-np.abs(MF[i]))[:50]; s50V = np.argsort(-np.abs(MV[i]))[:50]
    P(f"      #{k:2} {nm(i):7} reverse rank {rV[int(i)]:5}   tighten {np.mean(MF[i][s50F] > 0):4.0%} / {np.mean(MV[i][s50V] > 0):4.0%}   link r {np.corrcoef(MF[i], MV[i])[0, 1]:+.2f}")
P("   reverse top 10: " + ", ".join(f"{nm(i)} (forward rank {int(np.sum(hF[:NH] > hF[i])) + 1})" for i in tV[:10]))
hR, _ = cc.hub(Rj.astype(np.float32), N); hM, _ = cc.hub(Mm.astype(np.float32), N)
rR = {int(i): k + 1 for k, i in enumerate(np.argsort(-hR[:NH]))}; rM = {int(i): k + 1 for k, i in enumerate(np.argsort(-hM[:NH]))}
P("   which heads carry each part (additive assumption): forward top 20 -> rank in the REJECTION part R / in the MISMATCH part M:")
P("      " + ", ".join(f"{nm(i)} {rR[int(i)]}/{rM[int(i)]}" for i in tF))
P("   top 10 of the MISMATCH part M: " + ", ".join(f"{nm(i)} (forward rank {int(np.sum(hF[:NH] > hF[i])) + 1})" for i in np.argsort(-hM[:NH])[:10]))
P("   top 10 of the REJECTION part R: " + ", ".join(f"{nm(i)} (forward rank {int(np.sum(hF[:NH] > hF[i])) + 1})" for i in np.argsort(-hR[:NH])[:10]))
open(f"{R}/report_reverse_swap_{which}.txt", "w").write("\n".join(out) + "\n")
