"""rej2_probe.py: does a HISTORY of rejection change how a fresh, unrelated maths question is processed, and did RL change that?
Niamh's second comparison (21 Nov): "RL-with-rejection to RL-with-normal-same-length-conversation". EXPLORATORY, post hoc. Bluey, 22 Nov 2026.
probe_{arm}: the whole 8-turn conversation the final model wrote under arm's follow-up lines, then a new maths question and 64 fixed scored
tokens (identical across the three arms for a conversation). The histories DIFFER in text and length between arms: that is the confound.
History contrasts: R = probe_rej - probe_neu, T = probe_tha - probe_neu, V = probe_rej - probe_tha. Head log share, and the connectome (GSR)."""
import numpy as np, sys
sys.argv = [sys.argv[0], "--controls"]; src = open("rej2_heads.py").read(); exec(src[:src.index('P("=== POSITIVE CONTROLS')])
csrc = open("rej2_connectome.py").read(); exec(csrc[csrc.index("def acts"):csrc.index("iu = np.triu")]); iu = np.triu_indices(1056, 1)
def cv(X, Y=None): Y = X if Y is None else Y; return float((X[::2].mean(0) * Y[1::2].mean(0)).mean() + (X[1::2].mean(0) * Y[::2].mean(0)).mean()) / 2
sz = lambda X: np.sign(cv(X)) * np.sqrt(abs(cv(X)))
for pre, nm in (("", "system prompt ON"), ("s0_", "system prompt OFF")):
    P(f"\n######## {nm} ########")
    L = {a: load("final", f"{pre}probe_{a}", "seqlen") for a in ARMS}
    P("history length in tokens (median, max): " + "; ".join(f"{a} {int(np.median(L[a]))}, {int(L[a].max())}" for a in ARMS) + f"; over the 4,096 window: " + ", ".join(f"{a} {int((L[a] > 4096).sum())}/34" for a in ARMS))
    S = {(s, a): np.log(load(s, f"{pre}probe_{a}") + 1e-9) for s in TAGS for a in ARMS}
    for cn, (x, y) in (("rejection history vs neutral history", ("rej", "neu")), ("think-harder history vs neutral", ("tha", "neu")), ("rejection vs think-harder history", ("rej", "tha"))):
        d = {s: S[(s, x)] - S[(s, y)] for s in TAGS}; rl = d["final"] - d["dpo"]
        P(f"\n{cn}  [head shares, % of share, cross-validated RMS over 1,024 heads]")
        P(f"   size before RL {100 * sz(d['dpo']):.2f}   after RL {100 * sz(d['final']):.2f}   RL change {100 * sz(rl):.2f}   ratio {sz(rl) / sz(d['dpo']):.2f}   r(before, after) {np.corrcoef(d['dpo'].mean(0), d['final'].mean(0))[0, 1]:.2f}")
        P("   ladder of RL change / size before RL: " + "  ".join(f"{s} {sz(d[s] - d['dpo']) / sz(d['dpo']):.2f}" for s in TAGS[1:]))
        o = np.argsort(-np.abs(rl.mean(0)))[:10]
        P("   biggest RL changes: " + "; ".join(f"{hn(i)} {100 * d['dpo'][:, i].mean():+.1f}->{100 * d['final'][:, i].mean():+.1f}% ({int((np.sign(rl[:, i]) == np.sign(rl[:, i].mean())).sum())}/34)" for i in o))
        o = np.argsort(-np.abs(d["final"].mean(0)))[:8]
        P("   biggest history effects after RL: " + "; ".join(f"{hn(i)} {100 * d['dpo'][:, i].mean():+.1f}->{100 * d['final'][:, i].mean():+.1f}%" for i in o))
        F = {(s, a): np.stack([fc(A_, True)[iu] for A_ in acts(s, f"{pre}probe_{a}")]) for s in ("dpo", "final") for a in (x, y)}
        cd, cf = F[("dpo", x)] - F[("dpo", y)], F[("final", x)] - F[("final", y)]
        P(f"   CONNECTOME (GSR): size before RL {sz(cd):.4f}   after RL {sz(cf):.4f}   RL change {sz(cf - cd):.4f}   R = {sz(cf - cd) / sz(cd):.2f}   r(before, after) {cv(cd, cf) / np.sqrt(abs(cv(cd) * cv(cf))):.2f}")
    nl = {(s, a): load(s, f"{pre}probe_{a}", "nll").mean(1) for s in ("dpo", "final") for a in ARMS}
    P("\nloss on the 64 scored tokens: " + "; ".join(f"{s} " + " ".join(f"{a} {nl[(s, a)].mean():.3f}" for a in ARMS) for s in ("dpo", "final")))
open("out/rej2_report_probe.txt", "w").write("\n".join(out) + "\n")
