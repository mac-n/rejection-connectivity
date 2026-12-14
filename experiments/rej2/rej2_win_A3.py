"""rej2_win_A3.py: what is different DEEP in the thinking? Exploratory. Bluey, 22 Nov 2026 (Niamh, 12:26: "So what's happening deep into the thinking?").
(a) RL's plain effect on head shares (after-RL minus before-RL model, same text, as written) by distance into the thinking, prompt on / off.
(b) which layers carry the verdict's pull at each distance; (c) which heads carry RL's change to the verdict pull deep in the thinking, prompt on and off."""
import numpy as np
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True)); hn = lambda i: f"L{i // 32}H{i % 32}"
KN = {0: "start", 10: "512", 11: "1,024", 12: "2,048", 13: "3,072", 14: "4,096", 15: "6,144"}
def ld(tag, cond): z = np.load(f"out/win/wn__{tag}__{cond}.npz"); o = np.argsort(z["si"]); return {k: z[k][o] for k in ("win_wnorm", "wkind", "nwin", "forced")}
def cv(X, Y=None): Y = X if Y is None else Y; return float((X[::2].mean(0) * Y[1::2].mean(0)).mean() + (X[1::2].mean(0) * Y[::2].mean(0)).mean()) / 2
sz = lambda X: np.sign(cv(X)) * np.sqrt(abs(cv(X)))
def collect(pre, turns):
    R = {}
    for k in KN:
        L = {(tag, fb): np.zeros((34, 1024)) for tag in ("dpo", "final") for fb in ("rej", "tha")}; cnt = np.zeros(34)
        for t in turns:
            D = {key: ld(key[0], f"{pre}A_t{t}_rej_{key[1]}") for key in L}; z = D[("final", "rej")]
            for j in range(34):
                w = np.where(z["wkind"][j, :z["nwin"][j]] == k)[0]
                if not len(w): continue
                for key in L: L[key][j] += np.log(D[key]["win_wnorm"][j, w[0]].astype(np.float64) + 1e-9)
                cnt[j] += 1
        ok = cnt > 0; R[k] = {key: v[ok] / cnt[ok, None] for key, v in L.items()}
    return R
ON, OFF = collect("", (1, 4, 7)), collect("s0_", (1, 4, 7))
P("(a) RL's plain effect on head shares (same text, 'Still wrong' history as written), cross-validated RMS over heads, %, and the SYSTEM PROMPT's effect (on minus off)")
P("    distance | RL effect, prompt on | RL effect, prompt off | prompt effect before RL | prompt effect after RL")
for k in KN:
    a, b = ON[k], OFF[k]; n = min(len(a[("dpo", "rej")]), len(b[("dpo", "rej")]))
    P(f"    {KN[k]:7s}  |        {100 * sz(a[('final', 'rej')] - a[('dpo', 'rej')]):5.1f}         |        {100 * sz(b[('final', 'rej')] - b[('dpo', 'rej')]):5.1f}          |        {100 * sz(a[('dpo', 'rej')][:n] - b[('dpo', 'rej')][:n]):5.1f}            |        {100 * sz(a[('final', 'rej')][:n] - b[('final', 'rej')][:n]):5.1f}")
P("\n(b) the verdict's pull by layer group (after-RL model, prompt on): RMS over the group's heads, %.  'full' = the 8 layers that see the whole context (3, 7, ..., 31); 'window' = the 24 that see back 4,096 tokens")
full = np.isin(np.arange(1024) // 32, [3, 7, 11, 15, 19, 23, 27, 31]); grp = {"layers 0-7": np.arange(1024) // 32 < 8, "8-15": (np.arange(1024) // 32 >= 8) & (np.arange(1024) // 32 < 16), "16-23": (np.arange(1024) // 32 >= 16) & (np.arange(1024) // 32 < 24), "24-31": np.arange(1024) // 32 >= 24, "full": full, "window": ~full}
for k in KN:
    v = (ON[k][("final", "rej")] - ON[k][("final", "tha")]); P(f"    {KN[k]:7s}  " + "  ".join(f"{g} {100 * sz(v[:, m]):.2f}" for g, m in grp.items()))
P("\n(c) heads carrying RL's change to the verdict pull, at 2,048 tokens into the thinking: verdict pull before RL -> after RL (% of share)")
for nm, R in (("prompt ON", ON), ("prompt OFF", OFF)):
    for k in (12, 14):
        d, f = R[k][("dpo", "rej")] - R[k][("dpo", "tha")], R[k][("final", "rej")] - R[k][("final", "tha")]; rl = (f - d).mean(0); o = np.argsort(-np.abs(rl))[:12]
        P(f"  {nm}, {KN[k]}: " + "; ".join(f"{hn(i)} {100 * d[:, i].mean():+.1f}->{100 * f[:, i].mean():+.1f} ({int((np.sign((f - d)[:, i]) == np.sign(rl[i])).sum())}/{len(d)})" for i in o))
d1, f1 = ON[12][("dpo", "rej")] - ON[12][("dpo", "tha")], ON[12][("final", "rej")] - ON[12][("final", "tha")]; d0, f0 = OFF[12][("dpo", "rej")] - OFF[12][("dpo", "tha")], OFF[12][("final", "rej")] - OFF[12][("final", "tha")]
P(f"  RL's change at 2,048, prompt on vs prompt off, correlation across heads: r = {np.corrcoef((f1 - d1).mean(0), (f0 - d0).mean(0))[0, 1]:+.2f};  start window: r = " + f"{np.corrcoef((ON[0][('final','rej')]-ON[0][('final','tha')]-ON[0][('dpo','rej')]+ON[0][('dpo','tha')]).mean(0), (OFF[0][('final','rej')]-OFF[0][('final','tha')]-OFF[0][('dpo','rej')]+OFF[0][('dpo','tha')]).mean(0))[0,1]:+.2f}")
open("out/rej2_report_win_A3.txt", "w").write("\n".join(out) + "\n")
