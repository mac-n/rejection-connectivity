"""rej2_win_C.py: part C of rej2-win. Each model READS both models' thinking (writer x reader), the same 12 conversations. Exploratory; 12 conversations,
one sample each. Writers: f = after-RL model wrote it, d = before-RL model wrote it. Readers: dpo (before RL), final (after RL).
(1) loss: how well each reader predicts each writer's thinking.
(2) reader effect = after-RL reader minus before-RL reader on the SAME text (clean), by writer, follow-up line and distance into the thinking.
(3) own-text interaction, per head: (after-RL reader: own text - other's text) - (before-RL reader: same difference). Text differs between writers, so this
    is across conversations, not token-matched."""
import numpy as np
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True)); hn = lambda i: f"L{i // 32}H{i % 32}"; ARMS = ["rej", "tha", "neu"]
KN = {0: "start", 10: "512", 11: "1,024", 12: "2,048", 14: "4,096", 4: "end"}; AN = {"rej": "Still wrong", "tha": "think harder", "neu": "neutral"}
def ld(tag, cond): z = np.load(f"out/dpogen/wn__{tag}__{cond}.npz"); return {k: z[k] for k in ("win_wnorm", "win_nll", "wkind", "nwin", "si", "bin_nll", "nbin", "think_len")}
def grab(pre, w, turns, arm, kind, tag, key="win_wnorm"):         # -> {si: mean over turns of log share vector (or loss)}
    acc, cnt = {}, {}
    for t in turns:
        z = ld(tag, f"{pre}C_{w}_t{t}_{arm}")
        for j in range(len(z["si"])):
            k = np.where(z["wkind"][j, :z["nwin"][j]] == kind)[0]
            if not len(k): continue
            v = np.log(z["win_wnorm"][j, k[0]].astype(np.float64) + 1e-9) if key == "win_wnorm" else float(z["win_nll"][j, k[0]]); s = int(z["si"][j])
            acc[s] = acc.get(s, 0) + v; cnt[s] = cnt.get(s, 0) + 1
    return {s: acc[s] / cnt[s] for s in acc}
def cvs(X):
    if len(X) < 4: return float("nan")
    c = float((X[::2].mean(0) * X[1::2].mean(0)).mean()); return np.sign(c) * np.sqrt(abs(c))
T = (1, 4, 7)
for pre, nm in (("", "system prompt ON"), ("s0_", "system prompt OFF")):
    P(f"\n################ {nm} ################")
    P("(1) LOSS on the thinking (whole thinking, mean over 64-token bins; turns 1, 4, 7).  rows: who wrote it;  columns: who reads it")
    for arm in ARMS:
        line = []
        for w in ("d", "f"):
            for tag in ("dpo", "final"):
                v = []
                for t in T:
                    z = ld(tag, f"{pre}C_{w}_t{t}_{arm}"); v += [z["bin_nll"][j, :z["nbin"][j]].mean() for j in range(len(z["si"])) if z["nbin"][j]]
                line.append(f"{'before-RL' if w == 'd' else 'after-RL'} text read by {'before' if tag == 'dpo' else 'after'}-RL: {np.mean(v):.3f}")
        P(f"   {AN[arm]:12s} " + " | ".join(line))
    P("\n(2) READER EFFECT (after-RL reader vs before-RL reader, same text), % of head share, cross-validated over conversations; n = conversations with that window")
    P("    line          window  | on before-RL-written text (n) | on after-RL-written text (n)")
    for arm in ARMS:
        for k in KN:
            cell = []
            for w in ("d", "f"):
                a, b = grab(pre, w, T, arm, k, "final"), grab(pre, w, T, arm, k, "dpo"); ss = sorted(set(a) & set(b)); X = np.stack([a[s] - b[s] for s in ss]) if ss else np.zeros((0, 1024))
                cell.append(f"{100 * cvs(X):5.1f} ({len(ss):2d})")
            P(f"    {AN[arm]:12s}  {KN[k]:6s}  |        {cell[0]}              |        {cell[1]}")
    P("\n(3) OWN-TEXT INTERACTION per head at 1,024 tokens into the thinking (turns 1, 4, 7; rejection and think-harder lines pooled)")
    I = []
    for arm in ("rej", "tha"):
        g = {(w, tag): grab(pre, w, T, arm, 11, tag) for w in ("d", "f") for tag in ("dpo", "final")}; ss = sorted(set.intersection(*[set(v) for v in g.values()]))
        I += [(g[("f", "final")][s] - g[("d", "final")][s]) - (g[("f", "dpo")][s] - g[("d", "dpo")][s]) for s in ss]
    I = np.stack(I); m = I.mean(0); t = m / (I.std(0, ddof=1) / np.sqrt(len(I))); o = np.argsort(-np.abs(t))[:12]
    P(f"    units {len(I)}; size (cross-validated RMS over heads) {100 * cvs(I):.2f}%; heads with |t| > 4.7 (Bonferroni for 1,024): {int((np.abs(t) > 4.7).sum())}")
    P("    largest by t: " + "; ".join(f"{hn(i)} {100 * m[i]:+.1f}% (t {t[i]:+.1f})" for i in o))
    open("out/rej2_report_win_C.txt", "w").write("\n".join(out) + "\n")
