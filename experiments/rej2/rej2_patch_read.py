"""rej2_patch_read.py TAG TURN: read a patching result (rej2-steer). Fraction of the verdict gap closed by patching each head, and each head's rank."""
import numpy as np, sys
tag, t = sys.argv[1], sys.argv[2]; z = np.load(f"out/steer/pt__{tag}__t{t}.npz"); sp = [str(s) for s in z["specs"]]; lc, lp = z["loss_clean"], z["loss_patch"]; sc, spt = z["share_clean"].astype(float), z["share_patch"].astype(float)
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a))
gap = lc[1] - lc[0]; P(f"{tag} turn {t}: loss on the next thinking, verdict history {lc[0].mean():.3f}, think-harder history {lc[1].mean():.3f}; gap {gap.mean():+.3f}; no-op check max diff {np.abs(lp[:, :, sp.index('noop')] - lc).max():.5f}")
fA = (lp[0] - lc[0][:, None]).mean(0) / gap.mean(); fB = (lc[1][:, None] - lp[1]).mean(0) / gap.mean()        # A: verdict run patched from think-harder (loss rises toward tha); B: reverse (falls toward rej)
ds = sc[0] - sc[1]; den = np.sqrt((ds ** 2).sum(1)).mean(); sA = 1 - np.sqrt((((spt[0] - sc[1][:, None, :])) ** 2).sum(2)).mean(0) / den; sB = 1 - np.sqrt((((spt[1] - sc[0][:, None, :])) ** 2).sum(2)).mean(0) / den
single = [i for i, s in enumerate(sp) if s.startswith("L24H") and "+" not in s]; rk = lambda v, i: 1 + int((np.array([v[j] for j in single]) > v[i]).sum())
P("share of the verdict's effect removed by patching (100% = the patched run looks like the other history)")
P("  spec            loss gap closed: verdict->think-harder | think-harder->verdict || downstream shares (layers 25-31): A | B || conversations agreeing (A)")
for i in sorted(range(len(sp)), key=lambda i: -(fA[i] + fB[i])):
    if sp[i] == "noop": continue
    cons = int(((lp[0][:, i] - lc[0]) * np.sign(gap.mean()) > 0).sum()); tagr = f"  rank {rk(fA + fB, i)} of 32" if i in single else ""
    P(f"  {sp[i]:14s}        {100 * fA[i]:6.1f}%            |      {100 * fB[i]:6.1f}%        ||        {100 * sA[i]:5.1f}% | {100 * sB[i]:5.1f}%    || {cons}/{len(gap)}{tagr}")
open(f"out/rej2_report_patch_{tag}_t{t}.txt", "w").write("\n".join(out) + "\n")
