"""rej2_win_B.py: the WHOLE-CONTEXT connectome (rej2-win part B, see ../rej2_win_PLAN.md). Exploratory. Bluey, 22 Nov 2026.
Turn-7 swap units: the whole conversation with every follow-up line swapped (token-matched), read by the before-RL and after-RL models.
Node sizes at every position from the first follow-up line onward. FC per conversation = Pearson over the positions of a stretch (z-scored, GSR).
verdict = fb rej - fb tha; instruction = fb tha - fb neu (mean over the three texts with the prompt on; rejection text only with it off).
Sizes are cross-validated over odd/even conversations. R = size of RL's change / size before RL.
Stretches: all positions | earlier answers (identical tokens) | the follow-up lines themselves (DIFFERENT words between arms: the comparison there is
"reading the verdict words" vs "reading the think-harder words") | turn markers and labels | the first 66 thinking tokens (last night's stretch)."""
import numpy as np
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True)); ARMS = ["rej", "tha", "neu"]; iu = np.triu_indices(1056, 1)
def fc(a):
    z = (a - a.mean(0)) / (a.std(0) + 1e-8); g = z.mean(1, keepdims=True); z = z - g * (g * z).sum(0) / ((g * g).sum() + 1e-8); z = (z - z.mean(0)) / (z.std(0) + 1e-8); return ((z.T @ z) / len(z))[iu].astype(np.float32)
def cv(X, Y=None): Y = X if Y is None else Y; return float((X[::2].mean(0) * Y[1::2].mean(0)).mean() + (X[1::2].mean(0) * Y[::2].mean(0)).mean()) / 2
sz = lambda X: np.sign(cv(X)) * np.sqrt(abs(cv(X)))
STR = [("all positions from the first follow-up line", None), ("earlier answers only", (2,)), ("the follow-up lines themselves", (3, 4)), ("turn markers and labels", (6,)), ("first 66 thinking tokens", (5,))]
_c = {}
def unit_fc(tag, cond):
    if (tag, cond) not in _c:
        z = np.load(f"out/win/wn__{tag}__{cond}.npz"); o = np.argsort(z["si"]); ends = np.cumsum(z["full_n"]); st = ends - z["full_n"]; A = z["full_act"]; C = z["full_cls"]; res = {s: [] for s, _ in STR}; npos = {s: [] for s, _ in STR}
        for j in o:
            a = A[st[j]:ends[j]].astype(np.float32); c = C[st[j]:ends[j]]
            for s, cl in STR:
                m = np.ones(len(c), bool) if cl is None else np.isin(c, cl); res[s].append(fc(a[m])); npos[s].append(int(m.sum()))
        _c[(tag, cond)] = ({s: np.stack(v) for s, v in res.items()}, {s: int(np.median(v)) for s, v in npos.items()}, z["cls_wnorm"][o].astype(np.float64))
    return _c[(tag, cond)]
for pre, texts, nm in (("B_", ARMS, "system prompt ON (three texts)"), ("s0_B_", ["rej"], "system prompt OFF (rejection text only)")):
    P(f"\n######## {nm} ########"); P("stretch (median positions) | VERDICT: size before RL, after RL, RL change, R, r(before, after) | INSTRUCTION: same")
    F = {}; npos = None; S = {}
    for tag in ("dpo", "final"):
        for fb in ARMS:
            parts = [unit_fc(tag, f"{pre}t7_{x}_{fb}") for x in texts]; npos = parts[0][1]
            F[(tag, fb)] = {s: np.mean([p[0][s] for p in parts], 0) for s, _ in STR}; S[(tag, fb)] = np.mean([np.log(p[2] + 1e-9) for p in parts], 0)
    for s, _ in STR:
        line = []
        for x, y in (("rej", "tha"), ("tha", "neu")):
            d, f = F[("dpo", x)][s] - F[("dpo", y)][s], F[("final", x)][s] - F[("final", y)][s]
            line.append(f"{sz(d):.4f} {sz(f):.4f} {sz(f - d):.4f}  R={sz(f - d) / sz(d):.2f}  r={cv(d, f) / np.sqrt(abs(cv(d) * cv(f))):.2f}")
        P(f"{s:46s} ({npos[s]:5d}) | " + " | ".join(line))
    P("\nhead SHARES by where the model is reading (% of share, cross-validated RMS over 1,024 heads):")
    for q, qn in ((3, "at the earlier follow-up lines"), (4, "at the latest follow-up line"), (2, "at its earlier answers"), (6, "at turn markers and labels")):
        line = []
        for x, y in (("rej", "tha"), ("tha", "neu")):
            d, f = S[("dpo", x)][:, q] - S[("dpo", y)][:, q], S[("final", x)][:, q] - S[("final", y)][:, q]
            line.append(f"before RL {100 * sz(d):5.2f}  after {100 * sz(f):5.2f}  RL change {100 * sz(f - d):5.2f}  ratio {sz(f - d) / sz(d):.2f}")
        P(f"  {qn:32s} VERDICT: {line[0]} | INSTRUCTION: {line[1]}")
        d, f = S[("dpo", "rej")][:, q] - S[("dpo", "tha")][:, q], S[("final", "rej")][:, q] - S[("final", "tha")][:, q]; rl = (f - d).mean(0); o = np.argsort(-np.abs(rl))[:8]
        P("      biggest RL changes to the verdict effect: " + "; ".join(f"L{i // 32}H{i % 32} {100 * (np.exp(d[:, i].mean()) - 1):+.0f}->{100 * (np.exp(f[:, i].mean()) - 1):+.0f}%" for i in o))
    open("out/rej2_report_win_B.txt", "w").write("\n".join(out) + "\n")
