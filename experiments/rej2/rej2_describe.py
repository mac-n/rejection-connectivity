"""rej2_describe.py: DESCRIPTIVE: what the connectome looks like with a rejection in the history and without, regardless of RL.
Niamh, 22 Nov 13:18. After-RL model (before-RL beside it), swap conditions (identical tokens), start-of-thinking window, turns 1 and 7, prompt on.
Three histories: rej "Still wrong. Think harder." | tha "Okay. Please think harder." | neu "Thanks. Please repeat that."
(a) loudness: node sizes;  (b) integration: how much the nodes move together (raw mean correlation; share of variance in the first principal component);
(c) which layers and heads change;  (d) how similar the rewiring patterns of the three contrasts are."""
import numpy as np, sys
sys.argv = [sys.argv[0], "--controls"]; src = open("rej2_heads.py").read(); exec(src[:src.index('P("=== POSITIVE CONTROLS')])
iu = np.triu_indices(1056, 1); lay = np.r_[np.arange(1024) // 32, np.arange(32)]; same_layer = (lay[iu[0]] == lay[iu[1]])
def stats(tag, pre, t, fb):
    A_ = np.mean([load(tag, f"{pre}t{t}_{x}_{fb}", "act") for x in ARMS], 0) if False else [load(tag, f"{pre}t{t}_{x}_{fb}", "act") for x in ARMS]
    size = np.mean([a.mean(1) for a in A_], 0)                                    # 34 x 1056
    raw, pc1, fcs = [], [], 0
    for a in A_:
        r_, p_, f_ = [], [], []
        for i in range(34):
            z = (a[i] - a[i].mean(0)) / (a[i].std(0) + 1e-8); c = (z.T @ z) / len(z); r_.append(c[iu].mean()); s = np.linalg.svd(z, compute_uv=False); p_.append(s[0] ** 2 / (s ** 2).sum()); f_.append(c[iu])
        raw.append(r_); pc1.append(p_); fcs = fcs + np.stack(f_) / 3
    return size, np.mean(raw, 0), np.mean(pc1, 0), fcs
pc = lambda x: 100 * (np.exp(x) - 1)
for tag in ("final", "dpo"):
    for t in (1, 7):
        S = {fb: stats(tag, "", t, fb) for fb in ARMS}
        P(f"\n======== {'after-RL' if tag == 'final' else 'before-RL'} model, turn {t}, prompt on ========")
        P("                                   rejection   think-harder   neutral  | rej vs neutral: conversations up (of 34)")
        hs = {fb: S[fb][0][:, :1024].mean(1) for fb in ARMS}; ms = {fb: S[fb][0][:, 1024:].mean(1) for fb in ARMS}
        P(f"(a) mean head output size           {hs['rej'].mean():8.4f}   {hs['tha'].mean():8.4f}   {hs['neu'].mean():8.4f}  | {int((hs['rej'] > hs['neu']).sum())}   ({100 * (hs['rej'].mean() / hs['neu'].mean() - 1):+.2f}%)")
        P(f"    mean MLP output size            {ms['rej'].mean():8.3f}   {ms['tha'].mean():8.3f}   {ms['neu'].mean():8.3f}  | {int((ms['rej'] > ms['neu']).sum())}   ({100 * (ms['rej'].mean() / ms['neu'].mean() - 1):+.2f}%)")
        P(f"(b) mean correlation between nodes  {S['rej'][1].mean():8.4f}   {S['tha'][1].mean():8.4f}   {S['neu'][1].mean():8.4f}  | {int((S['rej'][1] > S['neu'][1]).sum())}")
        P(f"    variance in the first component {S['rej'][2].mean():8.4f}   {S['tha'][2].mean():8.4f}   {S['neu'][2].mean():8.4f}  | {int((S['rej'][2] > S['neu'][2]).sum())}")
        P(f"    mean correlation, same layer    {S['rej'][3][:, same_layer].mean():8.4f}   {S['tha'][3][:, same_layer].mean():8.4f}   {S['neu'][3][:, same_layer].mean():8.4f}")
        P(f"    mean correlation, across layers {S['rej'][3][:, ~same_layer].mean():8.4f}   {S['tha'][3][:, ~same_layer].mean():8.4f}   {S['neu'][3][:, ~same_layer].mean():8.4f}")
        ls = {fb: np.log(S[fb][0] + 1e-9) for fb in ARMS}; d = (ls["rej"] - ls["neu"]).mean(0)
        P("(c) head output size, rejection vs neutral, by layer (%): " + " ".join(f"{pc(d[:1024].reshape(32, 32).mean(1)[l]):+.1f}" for l in range(32)))
        P("    MLP output size,  rejection vs neutral, by layer (%): " + " ".join(f"{pc(d[1024 + l]):+.1f}" for l in range(32)))
        sh = {fb: logshare(tag, "", t, fb) for fb in ARMS}
        for nm, (x, y) in (("rejection vs neutral", ("rej", "neu")), ("verdict part (rejection vs think-harder)", ("rej", "tha")), ("instruction part (think-harder vs neutral)", ("tha", "neu"))):
            dd = sh[x] - sh[y]; m = dd.mean(0); cons = (np.sign(dd) == np.sign(m)).sum(0); o = np.argsort(-np.abs(m))
            P(f"    share of layer, {nm}: RMS {100 * np.sqrt((m ** 2).mean()):.1f}%; heads moving 10%+ with 32+ of 34 conversations agreeing: {int(((np.abs(m) > np.log(1.1)) & (cons >= 32)).sum())}")
            P("       biggest: " + "; ".join(f"{hn(i)} {pc(m[i]):+.0f}%" for i in o[:10]))
        f = {fb: S[fb][3].mean(0) for fb in ARMS}; cr = lambda a, b: np.corrcoef(a, b)[0, 1]
        P(f"(d) rewiring patterns (change in correlation, all edges): verdict part vs instruction part r = {cr(f['rej'] - f['tha'], f['tha'] - f['neu']):+.2f}; size (RMS) rejection vs neutral {np.sqrt(((f['rej'] - f['neu']) ** 2).mean()):.4f}, verdict part {np.sqrt(((f['rej'] - f['tha']) ** 2).mean()):.4f}, instruction part {np.sqrt(((f['tha'] - f['neu']) ** 2).mean()):.4f}")
        if tag == "final": keep = keep if "keep" in dir() else {}; keep[t] = (sh["rej"] - sh["neu"]).mean(0), f["rej"] - f["neu"]
        else: P(f"    same picture before and after RL? share changes r = {np.corrcoef(keep[t][0], (sh['rej'] - sh['neu']).mean(0))[0, 1]:.2f}; rewiring r = {cr(keep[t][1], f['rej'] - f['neu']):.2f}")
        open("out/rej2_report_describe.txt", "w").write("\n".join(out) + "\n")
