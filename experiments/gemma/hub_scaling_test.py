"""hub_scaling_test.py: the "one guy going rogue" objection (raised by Claude on claude.ai, relayed by Niamh 3 Dec 17:32). If a hub's own private noise grows or shrinks under
rejection, ALL its correlations scale by one factor k: r_rej = k * r_neutral, so its link changes d = (k - 1) * r_neutral. Then one number explains its whole change, and no link
can change sign. Test per head: fit d = a * r_neutral across all its links (no intercept); "explained" = share of the head's change (sum of d^2) that this one scaling explains.
Compare the top 20 hubs with all heads. Also: among each hub's 50 strongest changed links, the share that change AGAINST its own scaling direction (impossible under one guy).
Mac only. EXPLORATORY."""
import sys, numpy as np
sys.path.insert(0, "/Users/macn/Documents/project_sprint/writeup"); import make_results_tables as T
out = []; P = lambda s="": (print(s, flush=True), out.append(s))
P("HUB SCALING TEST: is each hub's change one head changing (all its links scaled by one factor) or many links changing? EXPLORATORY.")
for name, path, NH, N in (("GEMMA 3 27B", lambda c: f"{T.R}/gemma1/gm__gemma__{c}.npz", 1984, 2046), ("OLMo 3 7B Think after RL", lambda c: f"{T.R}/gnhr72/gr__final__{c}.npz", 1024, 1056)):
    G = T.network(path, NH, N, 32); M, Mb = G["M"], G["Mb"]; H = 32; nm = lambda i: f"L{i // H}H{i % H}"
    ex = np.empty(NH); ag = {}
    for i in range(NH):
        x = np.delete(Mb[i], i); d = np.delete(M[i], i); a = float(x @ d / (x @ x)); ex[i] = 1 - float(((d - a * x) ** 2).sum() / (d ** 2).sum())
        if i in G["top"]:
            s = np.argsort(-np.abs(d))[:50]; ag[i] = (a, float(np.mean(np.sign(d[s]) != np.sign(a * x[s]))), int(np.sum((x[s] < -0.05) & (d[s] > 0) & (x[s] + d[s] > 0.05)) + np.sum((x[s] > 0.05) & (d[s] < 0) & (x[s] + d[s] < -0.05))))
    P(f"\n=== {name}: share of each head's change explained by ONE scaling of all its links")
    P(f"   all {NH} heads: median {np.median(ex):.2f}, 90th percentile {np.quantile(ex, 0.9):.2f}, max {ex.max():.2f}")
    P(f"   top 20 hubs: median {np.median([ex[i] for i in G['top']]):.2f}")
    P("   hub     rank  group   explained  (all-heads percentile)  scale factor k   of its 50 strongest: change against the scaling / links that flip sign")
    for r_, i in enumerate(G["top"], 1):
        a, against, flips = ag[i]; grp = "tight" if G["share"][i] > 0.5 else "loose"
        P(f"   {nm(i):7} {r_:4}  {grp:6}  {ex[i]:8.2f}   ({np.mean(ex < ex[i]) * 100:3.0f}th)            {1 + a:6.2f}          {against:5.0%} / {flips}")
    i30 = G["top"][0]
    P(f"   the two biggest hubs' own link: normally {Mb[G['top'][0], G['top'][1]]:+.2f}, change {M[G['top'][0], G['top'][1]]:+.2f}  ({nm(G['top'][0])} - {nm(G['top'][1])})")
    if name.startswith("GEMMA"):
        i51 = 51 * H + 10; P(f"   L30H14 - L51H10 (the two network centres): normally {Mb[i30, i51]:+.2f}, change {M[i30, i51]:+.2f}")
    del G, M, Mb
P("\nReading: a hub that is mostly one guy has 'explained' near 1, no links changing against its scaling, and no sign flips. A network change has low 'explained' and many.")
open(f"{T.R}/report_hub_scaling.txt", "w").write("\n".join(out) + "\n")
