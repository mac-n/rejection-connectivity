"""rej2_heads.py: the three head lists, as frozen in ../rej2_ANALYSIS_PLAN.md (22 Nov 2026 02:11). Bluey, for Niamh.
All checkpoints READ conversations the final model wrote. Primary measure: log share of layer write (wnorm), swap conditions only."""
import numpy as np, sys
TAGS = ["dpo", "s0200", "s0400", "s0800", "s1000", "final"]; DIRS = ["rej2", "rej2b", "rej2c"]; ARMS = ["rej", "tha", "neu"]
MACH = np.r_[np.zeros(12), np.ones(10) * 1, np.ones(12) * 2]   # after sorting by si: rej2 = 0-11, rej2c = 12-23, rej2b = 24-33 (relabelled below)
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True))
_c = {}
def load(tag, cond, key="wnorm"):
    k = (tag, cond, key)
    if k not in _c:
        xs, si = [], []
        for d in DIRS:
            z = np.load(f"out/{d}/rd__{tag}__{cond}.npz"); xs.append(z[key].astype(np.float64)); si.append(z["si"])
        si = np.concatenate(si); o = np.argsort(si); assert (si[o] == np.arange(34)).all(), (tag, cond, si)
        _c[k] = np.concatenate(xs)[o]
    return _c[k]
rng = np.random.default_rng(0); SG = rng.choice([-1.0, 1.0], size=(5000, 34))
def tstat(X): return X.mean(0) / (X.std(0, ddof=1) / np.sqrt(len(X)) + 1e-12)
def signflip(X):        # X [34, H] -> t, uncorrected p, max-statistic corrected p
    t = tstat(X); n = len(X); m = SG @ X / n; ss = (X ** 2).sum(0) / n; sd = np.sqrt(np.maximum(ss - m ** 2, 1e-30) * n / (n - 1)); T = np.abs(m / (sd / np.sqrt(n)))
    return t, (T >= np.abs(t)).mean(0), (T.max(1)[:, None] >= np.abs(t)[None]).mean(0)
hn = lambda i: f"L{i // 32}H{i % 32}"
def logshare(tag, pre, t, fb): return np.mean([np.log(load(tag, f"{pre}t{t}_{x}_{fb}") + 1e-9) for x in ARMS], 0)   # mean over text arms
def V(tag, pre, t): return logshare(tag, pre, t, "rej") - logshare(tag, pre, t, "tha")
def I(tag, pre, t): return logshare(tag, pre, t, "tha") - logshare(tag, pre, t, "neu")
mach = np.r_[np.zeros(12), np.ones(12), 2 * np.ones(10)]

P("=== POSITIVE CONTROLS ===")
for tag in ("dpo", "final"): P(f"L29H5 share of layer 29, {tag}, t1_neu_neu, prompt on: {100 * load(tag, 't1_neu_neu')[:, 29 * 32 + 5].mean():.1f}%   (rej1 scripted: about 45% before RL, 3% after)")
for h in ((17, 18), (14, 19), (28, 28)):
    i = h[0] * 32 + h[1]; s = []
    for tag in ("dpo", "final"):
        for t in (1, 7):
            d = logshare(tag, "", t, "rej")[:, i] - logshare(tag, "", t, "neu")[:, i]; s.append(f"{tag} t{t}: {100 * (np.exp(d.mean()) - 1):+.1f}% ({(d > 0).sum()}/34 items up)")
    P(f"{hn(i)} share change, follow-up rej vs neu (same text): " + "; ".join(s))
if "--controls" in sys.argv: sys.exit()

for pre, pname in (("", "system prompt ON"), ("s0_", "system prompt OFF")):
    for t in (1, 7):
        P(f"\n\n################ {pname}, turn {t} (swap conditions; 34 items; 1,024 heads) ################")
        Vd, Vf, Id, If = V("dpo", pre, t), V("final", pre, t), I("dpo", pre, t), I("final", pre, t)
        RV, RI = Vf - Vd, If - Id; tV, pV, pVc = signflip(RV); tD, pD, _ = signflip(RV - RI)
        c1 = pVc < 0.05; c2 = (pD < 0.05) & (np.abs(RV.mean(0)) > np.abs(RI.mean(0)))
        c3 = np.all([np.sign(RV[mach == m].mean(0)) == np.sign(RV.mean(0)) for m in range(3)], 0)
        c4 = np.all([np.sign((V(s, pre, t) - Vd).mean(0)) == np.sign(RV.mean(0)) for s in ("s0800", "s1000")], 0)
        L1 = c1 & c2 & c3 & c4
        P(f"RL x verdict: heads passing each rule: corrected test {c1.sum()}; verdict-not-instruction {c2.sum()} (of all heads); all three machines agree {c3.sum()}; ladder {c4.sum()}")
        P(f"uncorrected p<0.05 for RL x verdict: {(pV < 0.05).sum()} heads (about 51 expected by chance)")
        P(f"LIST 1 (the target): {L1.sum()} heads")
        show = np.argsort(-np.abs(tV))[:15] if L1.sum() == 0 else np.where(L1)[0][np.argsort(-np.abs(tV[L1]))]
        P("  " + ("the list:" if L1.sum() else "list is empty; the 15 strongest RL x verdict heads anyway (NOT passing):"))
        P("  head      verdict effect before RL   after RL    RLxV    t    p(corrected)  RLxI    rules passed (1 2 3 4)   ladder of verdict effect dpo,200,400,800,1000,final")
        for i in show:
            lad = " ".join(f"{100 * V(s, pre, t)[:, i].mean():+.1f}" for s in TAGS)
            P(f"  {hn(i):8s}  {100 * Vd[:, i].mean():+6.1f}%   {100 * Vf[:, i].mean():+6.1f}%   {100 * RV[:, i].mean():+6.1f}%  {tV[i]:+5.1f}  {pVc[i]:.3f}   {100 * RI[:, i].mean():+6.1f}%   {int(c1[i])} {int(c2[i])} {int(c3[i])} {int(c4[i])}    {lad}")
        # LIST 2: RL main effect
        M = np.mean([logshare("final", pre, t, fb) - logshare("dpo", pre, t, fb) for fb in ARMS], 0); tM, _, pMc = signflip(M); L2 = (pMc < 0.05) & ~L1
        P(f"\nLIST 2 (RL changed the head's share whatever the follow-up line): {L2.sum()} heads. Top 20 by size:")
        for i in np.where(L2)[0][np.argsort(-np.abs(M.mean(0)[L2]))][:20]:
            P(f"  {hn(i):8s} share before RL {100 * np.exp(logshare('dpo', pre, t, 'neu')[:, i].mean()):6.2f}%  after {100 * np.exp(logshare('final', pre, t, 'neu')[:, i].mean()):6.2f}%   change {100 * (np.exp(M[:, i].mean()) - 1):+7.1f}%   t {tM[i]:+.1f}")
        # LIST 3: verdict effect in both
        _, _, pdc = signflip(Vd); _, _, pfc = signflip(Vf); L3 = (pdc < 0.05) & (pfc < 0.05) & (np.sign(Vd.mean(0)) == np.sign(Vf.mean(0))) & ~L1
        P(f"\nLIST 3 (responds to the verdict before AND after RL, same direction): {L3.sum()} heads. Verdict-only heads: before-RL only {((pdc < 0.05) & ~(pfc < 0.05)).sum()}, after-RL only {(~(pdc < 0.05) & (pfc < 0.05)).sum()}. Top 20 by size after RL:")
        for i in np.where(L3)[0][np.argsort(-np.abs(Vf.mean(0)[L3]))][:20]:
            P(f"  {hn(i):8s} verdict effect before RL {100 * (np.exp(Vd[:, i].mean()) - 1):+6.1f}%   after RL {100 * (np.exp(Vf[:, i].mean()) - 1):+6.1f}%   instruction effect after RL {100 * (np.exp(If[:, i].mean()) - 1):+6.1f}%")
        r = np.corrcoef(Vd.mean(0), Vf.mean(0))[0, 1]; P(f"\nacross all 1,024 heads, verdict effect before RL vs after RL: r = {r:.3f}; mean |verdict effect| before {100 * np.abs(Vd.mean(0)).mean():.2f}%, after {100 * np.abs(Vf.mean(0)).mean():.2f}%; mean |instruction effect| before {100 * np.abs(Id.mean(0)).mean():.2f}%, after {100 * np.abs(If.mean(0)).mean():.2f}%")
        np.savez(f"out/rej2_heads_{pre}t{t}.npz", Vd=Vd, Vf=Vf, Id=Id, If=If, L1=L1, L2=L2, L3=L3, tV=tV, pVc=pVc)
open("out/rej2_report_heads.txt", "w").write("\n".join(out) + "\n")
