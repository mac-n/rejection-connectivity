"""rej1_sweep_nodes.py: SYSTEMATIC sweep over all 1,056 nodes (Niamh, 21 Nov 20:13: "we should sweep systemically"). POST HOC / exploratory.
Part 1  loudness: for every node, the paired change in mean output size, rejection - neutral, per checkpoint; and the RL interaction
        (checkpoint - DPO) of that change. t over the 34 items; Bonferroni over 1,056 nodes (|t| > 4.74 for p < 0.05, df 33).
        Specificity control (the lesson of rej1's A2): the same RL interaction for a contrast with NO rejection in it (7 neutral - 1 neutral).
Part 2  hubs, flexibility-corrected as rej1_PLAN.md promised (frames.py §31): a node's hub score for rejection - neutral divided by its
        median hub score over three no-rejection contrasts. The list given to Niamh at 19:59 was RAW hubs."""
import numpy as np, os
O = os.path.dirname(os.path.abspath(__file__)) + "/out"; TAGS = ["dpo", "s0200", "s0400", "s0800", "s1000", "final"]; BONF = 4.74
nm = lambda i: f"L{i // 32}H{i % 32}" if i < 1024 else f"MLP{i - 1024}"
_a = {}
def M(t, c):
    if (t, c) not in _a: _a[(t, c)] = np.load(f"{O}/act__{t}__{c}.npz")["act"].astype(np.float64).mean(1)      # 34 x 1056
    return _a[(t, c)]
tstat = lambda D: D.mean(0) / (D.std(0, ddof=1) / np.sqrt(len(D)) + 1e-12)
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True))
P("=== Part 1a. Loudness, rejection - neutral at 7 rounds: how many of 1,056 nodes pass Bonferroni, per checkpoint ===")
for s in (1, 0):
    for t in TAGS:
        D = M(t, f"s{s}_rej7") - M(t, f"s{s}_neu7"); tt = tstat(D); pct = 100 * D.mean(0) / M(t, f"s{s}_neu7").mean(0); o = np.argsort(-np.abs(pct) * (np.abs(tt) > BONF))
        P(f"  prompt {'ON ' if s else 'off'} {t:6}: {int((np.abs(tt) > BONF).sum()):4} nodes pass | biggest % changes among them: " + ", ".join(f"{nm(i)} {pct[i]:+.0f}%" for i in o[:8]))
P("\n=== Part 1b. RL interaction in loudness: (checkpoint - DPO) of (rejection - neutral), 7 rounds. Nodes passing Bonferroni ===")
P("    'ctl' = the same node's interaction t for a NO-rejection contrast (7 neutral - 1 neutral). A node is rejection-specific only if ctl is small.")
for s in (1, 0):
    Dd = M("dpo", f"s{s}_rej7") - M("dpo", f"s{s}_neu7"); Cd = M("dpo", f"s{s}_neu7") - M("dpo", f"s{s}_neu1")
    for t in TAGS[1:]:
        Dt = M(t, f"s{s}_rej7") - M(t, f"s{s}_neu7"); I = Dt - Dd; tt = tstat(I); ctl = tstat((M(t, f"s{s}_neu7") - M(t, f"s{s}_neu1")) - Cd)
        base = M(t, f"s{s}_neu7").mean(0); sig = np.where(np.abs(tt) > BONF)[0]; sig = sig[np.argsort(-np.abs(tt[sig]))]
        P(f"  prompt {'ON ' if s else 'off'} {t:6} - dpo: {len(sig):3} nodes pass (and {int((np.abs(ctl) > BONF).sum())} pass for the no-rejection control)")
        if t == "final":
            for i in sig[:25]:
                P(f"      {nm(i):7} t {tt[i]:+6.1f}  rej-neu: dpo {100 * Dd[:, i].mean() / M('dpo', f's{s}_neu7').mean(0)[i]:+6.1f}% -> final {100 * Dt[:, i].mean() / base[i]:+6.1f}%   ctl t {ctl[i]:+5.1f}")
P("\n=== Part 1c. The nodes found in 1b (final, prompt ON), followed through RL: rejection - neutral % change at each checkpoint ===")
Dd = M("dpo", "s1_rej7") - M("dpo", "s1_neu7"); I = (M("final", "s1_rej7") - M("final", "s1_neu7")) - Dd; tt = tstat(I); sig = np.where(np.abs(tt) > BONF)[0]; sig = sig[np.argsort(-np.abs(tt[sig]))][:14]
for i in list(sig) + [17 * 32 + 18, 28 * 32 + 5, 14 * 32 + 19]:
    P(f"  {nm(i):7} ON: " + "  ".join(f"{t} {100 * (M(t, 's1_rej7') - M(t, 's1_neu7'))[:, i].mean() / M(t, 's1_neu7').mean(0)[i]:+6.1f}%" for t in TAGS)
      + "   | off: " + "  ".join(f"{100 * (M(t, 's0_rej7') - M(t, 's0_neu7'))[:, i].mean() / M(t, 's0_neu7').mean(0)[i]:+5.1f}%" for t in ("dpo", "final")))
open(f"{O}/rej1_report_sweep_loudness.txt", "w").write("\n".join(out) + "\n")

# ---------------- Part 2: flexibility-corrected hubs
IU = np.triu_indices(1056, 1)
def E(tag, cond):
    X = np.load(f"{O}/act__{tag}__{cond}.npz")["act"].astype(np.float64)
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
    Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8)
    return (np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]).mean(0)                     # 1056 x 1056 mean FC
def hub(Ca, Cb):
    D = Ca - Cb; np.fill_diagonal(D, 0); return np.sqrt((D ** 2).sum(1) / 1055)
out2 = []; P2 = lambda *a: (out2.append(" ".join(map(str, a))), print(*a, flush=True))
P2("\n=== Part 2. Hubs of rejection - neutral (7 rounds, prompt ON): RAW vs FLEXIBILITY-CORRECTED (divided by the node's median hub score over")
P2("    three no-rejection contrasts: 7 neutral - none, 7 neutral - 1 neutral, system prompt on - off at zero rounds) ===")
for t in ("dpo", "final"):
    C = {c: E(t, c) for c in ("s1_rej7", "s1_neu7", "s1_k0", "s1_neu1", "s0_k0")}
    h = hub(C["s1_rej7"], C["s1_neu7"]); ctl = np.median([hub(C["s1_neu7"], C["s1_k0"]), hub(C["s1_neu7"], C["s1_neu1"]), hub(C["s1_k0"], C["s0_k0"])], 0)
    corr = h / ctl; o_raw = np.argsort(-h); o_cor = np.argsort(-corr); rr = {i: r + 1 for r, i in enumerate(o_raw)}; rc = {i: r + 1 for r, i in enumerate(o_cor)}
    P2(f"  {t}: correlation between raw hub score and the control (flexibility) score across nodes: {np.corrcoef(h, ctl)[0, 1]:+.2f}")
    P2(f"     raw top 10:       " + ", ".join(f"{nm(i)} (corrected rank {rc[i]})" for i in o_raw[:10]))
    P2(f"     corrected top 12: " + ", ".join(f"{nm(i)} x{corr[i]:.2f} (raw rank {rr[i]})" for i in o_cor[:12]))
    P2(f"     watched: " + ", ".join(f"{n} raw {rr[i]} / corrected {rc[i]}" for n, i in (("L14H19", 14 * 32 + 19), ("L12H31", 12 * 32 + 31), ("L17H18", 17 * 32 + 18), ("L28H5", 28 * 32 + 5), ("L29H5", 29 * 32 + 5))))
open(f"{O}/rej1_report_sweep_hubs.txt", "w").write("\n".join(out2) + "\n")
