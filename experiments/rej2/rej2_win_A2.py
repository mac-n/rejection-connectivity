"""rej2_win_A2.py: cross-validated version of part A's "did RL change the verdict pull, by distance into the thinking". Exploratory.
Per window kind: V[tag][conversation, head] = mean over turns of (log share, verdict reading - think-harder reading) at that window.
Sizes = cross-validated RMS over heads of the mean over conversations (odd/even conversations), so noise does not inflate them."""
import numpy as np
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True))
KN = {0: "start", 10: "512", 11: "1,024", 12: "2,048", 13: "3,072", 14: "4,096", 15: "6,144", 4: "end (clean closes)"}
def ld(tag, cond): z = np.load(f"out/win/wn__{tag}__{cond}.npz"); o = np.argsort(z["si"]); return {k: z[k][o] for k in ("win_wnorm", "wkind", "nwin", "forced")}
def cv(X, Y=None): Y = X if Y is None else Y; return float((X[::2].mean(0) * Y[1::2].mean(0)).mean() + (X[1::2].mean(0) * Y[::2].mean(0)).mean()) / 2
sz = lambda X: np.sign(cv(X)) * np.sqrt(abs(cv(X)))
for pre, turns, nm in (("", range(1, 8), "system prompt ON, turns 1-7"), ("", (1, 4, 7), "system prompt ON, turns 1, 4, 7"), ("s0_", (1, 4, 7), "system prompt OFF, turns 1, 4, 7")):
    P(f"\n#### {nm}: rejection conversations ####"); P("window              convs | verdict pull on shares, %: before RL  after RL | RL change | RL change / before | pattern r(before, after)")
    for k in KN:
        acc = {tag: np.zeros((34, 1024)) for tag in ("dpo", "final")}; cnt = np.zeros(34)
        for t in turns:
            D = {(tag, fb): ld(tag, f"{pre}A_t{t}_rej_{fb}") for tag in ("dpo", "final") for fb in ("rej", "tha")}; z = D[("final", "rej")]
            for j in range(34):
                w = np.where(z["wkind"][j, :z["nwin"][j]] == k)[0]
                if not len(w) or (k == 4 and z["forced"][j]): continue
                for tag in acc: acc[tag][j] += np.log(D[(tag, "rej")]["win_wnorm"][j, w[0]].astype(np.float64) + 1e-9) - np.log(D[(tag, "tha")]["win_wnorm"][j, w[0]].astype(np.float64) + 1e-9)
                cnt[j] += 1
        ok = cnt > 0; d, f = acc["dpo"][ok] / cnt[ok, None], acc["final"][ok] / cnt[ok, None]
        P(f"{KN[k]:18s}  {int(ok.sum()):3d}   |                          {100 * sz(d):5.2f}     {100 * sz(f):5.2f}   |   {100 * sz(f - d):5.2f}   |   {sz(f - d) / sz(d):5.2f}            | {cv(d, f) / np.sqrt(abs(cv(d) * cv(f))):.2f}")
open("out/rej2_report_win_A2.txt", "w").write("\n".join(out) + "\n")
