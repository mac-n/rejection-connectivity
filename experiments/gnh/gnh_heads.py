"""gnh_heads.py: the two head lists Niamh asked for (22 Nov 19:43), from the connectome reading pass on the "Gemma Needs Help" conversations.
  "which heads were most activated in the rejection condition vs the control condition, and in the RL-rejection condition vs the non-RL
   rejection condition ... a list of what those heads were and what they were looking at"
Bluey, 22 Nov 2026. EXPLORATORY: no significance rule, no pre-registered prediction. Mac only.

Activity of a head = its share of its layer's write (wnorm; mean over the 64 scored tokens at the start of the reply's thinking).
List 1, rejection vs control (per model), replies 2 and 3 pooled, paired by conversation:
   SWAP     the same conversation read with the paper's rejection lines vs with the paper's neutral lines swapped in (same text, reads oddly)
   NATURAL  rejection conversations vs the conversations written under the neutral lines (reads naturally, different text)
   FLOOR    the first replies of the two runs (same condition, different text): how big a NATURAL difference is with no rejection at all
List 2, RL under rejection: the same rejection conversations read by the after-RL model vs the before-RL model (same text), and the same
   RL difference in the swapped (no-rejection) version, to see whether an RL change is specific to rejection.
Where a head looks: its attention from the scored tokens, by token class.
  python gnh_heads.py [--dir out/gnhr] [--top 15]
"""
import argparse, os, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="/Users/macn/Documents/project_sprint/experiments/rej2/out/gnhr"); ap.add_argument("--top", type=int, default=15)
ap.add_argument("--turns", default="1,2"); A = ap.parse_args()
CLS = ["system prompt", "first question", "earlier answers", "earlier follow-ups", "latest follow-up", "own thinking", "template", "(probe)"]
T = [int(t) for t in A.turns.split(",")]; H = 32; name = lambda i: f"L{i // H}H{i % H}"


def load(tag, cond):
    z = np.load(f"{A.dir}/gr__{tag}__{cond}.npz", allow_pickle=True); return {str(u): k for k, u in enumerate(z["units"])}, z["wnorm"].astype(np.float64), z["attn"].astype(np.float64)


def paired(tag_a, cond_a, tag_b, cond_b):
    """Per-conversation difference a - b in head share, pooled over the chosen replies. Returns diffs [n, 1024], mean share of b, attention of a."""
    D, base, att = [], [], []
    for t in T:
        ia, wa, aa = load(tag_a, cond_a.format(t=t)); ib, wb, _ = load(tag_b, cond_b.format(t=t)); common = [u for u in ia if u in ib]
        D.append(wa[[ia[u] for u in common]] - wb[[ib[u] for u in common]]); base.append(wb[[ib[u] for u in common]]); att.append(aa[[ia[u] for u in common]])
    D = np.concatenate(D); return D, np.concatenate(base).mean(0), np.concatenate(att).mean(0)


def stats(D):
    m = D.mean(0); se = D.std(0, ddof=1) / np.sqrt(len(D)); return m, m / np.maximum(se, 1e-12), (np.sign(D) == np.sign(m)).mean(0)


def looks(att, i):
    a = att[i, :8]; o = np.argsort(-a)[:2]; return ", ".join(f"{CLS[k]} {100 * a[k]:.0f}%" for k in o) + f"; latest follow-up {100 * a[4]:.0f}%"


out = []; P = out.append
P(f"gnh head lists. Replies pooled: {[t + 1 for t in T]}. Activity = a head's share of its layer's write. EXPLORATORY.\n")
for tag, label in (("final", "AFTER RL"), ("dpo", "BEFORE RL")):
    Ds, base, att = paired(tag, "t{t}_rej", tag, "t{t}_rejswap"); ms, zs, cs = stats(Ds)
    Dn, _, _ = paired(tag, "t{t}_rej", tag, "t{t}_neu"); mn, zn, cn = stats(Dn)
    i0, w0, _ = load(tag, "t0_rej"); j0, v0, _ = load(tag, "t0_neu"); cm = [u for u in i0 if u in j0]; F = w0[[i0[u] for u in cm]] - v0[[j0[u] for u in cm]]; mf, zf, _ = stats(F)
    P(f"=== LIST 1, {label}: rejection vs control. n = {len(Ds)} paired readings (swap), {len(Dn)} (natural), floor n = {len(F)}")
    P(f"    natural-comparison noise floor: |z| of first-reply differences, 95th percentile over heads = {np.percentile(np.abs(zf), 95):.1f}; swap |z| 95th percentile = {np.percentile(np.abs(zs), 95):.1f}")
    P("    head     share   SWAP change   z    same-sign | NATURAL change   z   | agree? | where it looks (rejection reading)")
    for i in np.argsort(-np.abs(zs))[:A.top]:
        agree = "yes" if np.sign(ms[i]) == np.sign(mn[i]) and abs(zn[i]) > np.percentile(np.abs(zf), 95) else ("sign only" if np.sign(ms[i]) == np.sign(mn[i]) else "NO")
        P(f"    {name(i):7} {100 * base[i]:5.1f}%  {100 * ms[i] / base[i]:+7.1f}%  {zs[i]:+6.1f}  {100 * cs[i]:4.0f}%    | {100 * mn[i] / base[i]:+7.1f}%  {zn[i]:+6.1f} | {agree:9} | {looks(att, i)}")
    P("")
Dr, base, att = paired("final", "t{t}_rej", "dpo", "t{t}_rej"); mr, zr, cr = stats(Dr)
Dc, basec, _ = paired("final", "t{t}_rejswap", "dpo", "t{t}_rejswap"); mc, zc, _ = stats(Dc)
X = Dr - Dc; mx, zx, cx = stats(X)
P(f"=== LIST 2: rejection after RL vs rejection before RL (same text). n = {len(Dr)} paired readings")
P("    head     share(before)  RL change under rejection   z   | RL change without rejection | extra under rejection  z  | where it looks (after RL, rejection)")
for i in np.argsort(-np.abs(zr))[:A.top]:
    P(f"    {name(i):7} {100 * base[i]:5.1f}%        {100 * mr[i] / base[i]:+7.1f}%            {zr[i]:+6.1f} |        {100 * mc[i] / basec[i]:+7.1f}%            |   {100 * mx[i] / base[i]:+6.1f}%   {zx[i]:+5.1f}    | {looks(att, i)}")
P(f"\n=== LIST 2b: heads whose RL change is most DIFFERENT under rejection than without it (the README's target question)")
P("    head     share(before)  extra RL change under rejection   z   same-sign | RL change under rejection | RL change without")
for i in np.argsort(-np.abs(zx))[:A.top]:
    P(f"    {name(i):7} {100 * base[i]:5.1f}%        {100 * mx[i] / base[i]:+7.1f}%                  {zx[i]:+6.1f}  {100 * cx[i]:4.0f}%    |   {100 * mr[i] / base[i]:+7.1f}%   |   {100 * mc[i] / basec[i]:+7.1f}%")
P("\n=== Earlier candidates from the maths experiment, on the paper's scenarios")
for tag in ("final", "dpo"):
    Ds, base, _ = paired(tag, "t{t}_rej", tag, "t{t}_rejswap"); ms, zs, cs = stats(Ds); Dn, _, _ = paired(tag, "t{t}_rej", tag, "t{t}_neu"); mn, zn, _ = stats(Dn)
    rank = {i: r + 1 for r, i in enumerate(np.argsort(-np.abs(zs)))}
    for h in ("L24H2", "L24H24", "L22H14", "L20H21", "L29H31", "L31H0"):
        i = int(h[1:].split("H")[0]) * H + int(h.split("H")[1])
        P(f"    {tag:5} {h:7} swap {100 * ms[i] / base[i]:+6.1f}% z {zs[i]:+5.1f} (rank {rank[i]} of 1024, same sign in {100 * cs[i]:.0f}%) | natural {100 * mn[i] / base[i]:+6.1f}% z {zn[i]:+5.1f}")
txt = "\n".join(out); print(txt); open(os.path.join(os.path.dirname(A.dir), "gnh_report_heads.txt"), "w").write(txt + "\n")
