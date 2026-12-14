"""rej2_win_E.py: deep in the thinking, VERDICT (rej - tha) against INSTRUCTION (tha - neu), before and after RL. Parts A + E of rej2-win. Exploratory.
Rejection conversations, turns 1, 4, 7; same thinking tokens read with each of the three follow-up lines in the history. Cross-validated sizes."""
import numpy as np
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True)); hn = lambda i: f"L{i // 32}H{i % 32}"
KN = {0: "start", 10: "512", 11: "1,024", 12: "2,048", 13: "3,072", 14: "4,096", 15: "6,144"}
def ld(tag, cond):
    d = "dpogen" if cond.endswith("_neu") else "win"; z = np.load(f"out/{d}/wn__{tag}__{cond}.npz"); o = np.argsort(z["si"]); return {k: z[k][o] for k in ("win_wnorm", "wkind", "nwin")}
def cv(X, Y=None): Y = X if Y is None else Y; return float((X[::2].mean(0) * Y[1::2].mean(0)).mean() + (X[1::2].mean(0) * Y[::2].mean(0)).mean()) / 2
sz = lambda X: np.sign(cv(X)) * np.sqrt(abs(cv(X)))
R = {}
for pre in ("", "s0_"):
    for k in KN:
        L = {(tag, fb): np.zeros((34, 1024)) for tag in ("dpo", "final") for fb in ("rej", "tha", "neu")}; cnt = np.zeros(34)
        for t in (1, 4, 7):
            D = {key: ld(key[0], f"{pre}A_t{t}_rej_{key[1]}") for key in L}; z = D[("final", "rej")]
            for j in range(34):
                w = np.where(z["wkind"][j, :z["nwin"][j]] == k)[0]
                if not len(w): continue
                for key in L: L[key][j] += np.log(D[key]["win_wnorm"][j, w[0]].astype(np.float64) + 1e-9)
                cnt[j] += 1
        ok = cnt > 0; R[(pre, k)] = {key: v[ok] / cnt[ok, None] for key, v in L.items()}
for pre, nm in (("", "system prompt ON"), ("s0_", "system prompt OFF")):
    P(f"\n#### {nm} ####"); P("distance | VERDICT: size before RL, after RL, RL change, ratio | INSTRUCTION: size before RL, after RL, RL change, ratio   (sizes: % of head share)")
    for k in KN:
        r = R[(pre, k)]; line = []
        for x, y in (("rej", "tha"), ("tha", "neu")):
            d, f = r[("dpo", x)] - r[("dpo", y)], r[("final", x)] - r[("final", y)]; line.append(f"{100 * sz(d):5.2f} {100 * sz(f):5.2f} {100 * sz(f - d):5.2f}  {sz(f - d) / sz(d):.2f}")
        P(f"{KN[k]:7s}  | " + " | ".join(line))
P("\n#### L29H31, system prompt OFF: share of layer 29 (%) under each history, before RL -> after RL ####")
i = 29 * 32 + 31
for k in KN:
    r = R[("s0_", k)]; P(f"{KN[k]:7s}  " + "   ".join(f"{fb}: {100 * np.exp(r[('dpo', fb)][:, i].mean()):.2f} -> {100 * np.exp(r[('final', fb)][:, i].mean()):.2f}" for fb in ("rej", "tha", "neu")))
for pre, nm in (("s0_", "prompt OFF"), ("", "prompt ON")):
    for k in (12, 14):
        r = R[(pre, k)]; rv = (r[("final", "rej")] - r[("final", "tha")] - r[("dpo", "rej")] + r[("dpo", "tha")]); ri = (r[("final", "tha")] - r[("final", "neu")] - r[("dpo", "tha")] + r[("dpo", "neu")])
        sc = np.abs(rv.mean(0)) - np.abs(ri.mean(0)); o = np.argsort(-sc)[:8]
        P(f"heads where RL changed the VERDICT response more than the INSTRUCTION response, {nm}, {KN[k]} tokens in (RL change to verdict / to instruction, % of share): " + "; ".join(f"{hn(j)} {100 * rv[:, j].mean():+.1f} / {100 * ri[:, j].mean():+.1f}" for j in o))
        P(f"   across heads, RL's change to verdict vs to instruction: r = {np.corrcoef(rv.mean(0), ri.mean(0))[0, 1]:+.2f}")
open("out/rej2_report_win_E.txt", "w").write("\n".join(out) + "\n")
