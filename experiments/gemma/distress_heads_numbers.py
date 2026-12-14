"""distress_heads_numbers.py: numbers for Niamh's answer 5 (3 Dec 14:15): Gemma heads whose write under rejection points toward distress-like words (plain vocabulary reading),
their role in the rejection network, and how much their loudness changes. Same data as hub_vs_loudness.py / partners_of.py. Mac only. EXPLORATORY."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gemma1"; gm = json.load(open(f"{R}/gm_meta.json")); H = gm["heads"]; NH = gm["layers"] * H; N = NH + gm["layers"]
nm = lambda i: f"L{i // H}H{i % H}"; idx = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
A, E = {}, {}
for c in ("t1_rej", "t2_rej", "t1_rejswap", "t2_rejswap"):
    z = np.load(f"{R}/gm__gemma__{c}.npz", allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0; us = [str(u) for u in z["units"]]
    A[c] = {u: a[k, :, :NH].mean(0) for k, u in enumerate(us)}; E[c] = {u: cc.edges(a[k]) for k, u in enumerate(us)}
us = sorted(set.intersection(*[set(v) for v in A.values()]))
D = np.stack([(E["t1_rej"][u] + E["t2_rej"][u]) / 2 - (E["t1_rejswap"][u] + E["t2_rejswap"][u]) / 2 for u in us]); h, M = cc.hub(D.mean(0), N)
L = np.stack([np.log((A["t1_rej"][u] + A["t2_rej"][u]) / (A["t1_rejswap"][u] + A["t2_rejswap"][u])) for u in us]); lm = L.mean(0); se = L.std(0, ddof=1) / np.sqrt(len(L))
rh = {i: k + 1 for k, i in enumerate(np.argsort(-h[:NH]))}; rl = {i: k + 1 for k, i in enumerate(np.argsort(-np.abs(lm)))}
top8 = np.argsort(-h[:NH])[:8]; part = {j: sum(j in np.argsort(-np.abs(M[i]))[:30] for i in top8) for j in range(NH)}
W = json.load(open(f"{R}/gm_words.json"))["words"]["t2_rej-t2_rejswap"]
print(f"{len(us)} conversations; loudness = output size over the 64 scored tokens, rejection vs the same reply after a neutral line, replies 2 and 3. Ranks among {NH} heads.")
print(f"{'head':8} {'hub rank':>8} {'partner of top-8 hubs':>21} {'loudness change':>16} {'95% range':>15} {'louder in':>9} {'loudness rank':>13} | writes toward (reply 3)")
for s in sys.argv[1:]:
    i = idx(s); lo, hi = 100 * (np.exp(lm[i] - 1.96 * se[i]) - 1), 100 * (np.exp(lm[i] + 1.96 * se[i]) - 1)
    print(f"{s:8} {rh[i]:8} {part[i]:>21} {100 * (np.exp(lm[i]) - 1):+15.1f}% {f'{lo:+.1f} to {hi:+.1f}%':>15} {np.mean(L[:, i] > 0):9.0%} {rl[i]:13} | " + " ".join((repr(t)[1:-1].strip() or '_') for t in W['toward'][i][:8]))
med = np.median(np.abs(100 * (np.exp(lm[:NH]) - 1))); print(f"for scale: the median head's loudness change is {med:.1f}% either way; the largest is {100 * (np.exp(lm[np.argmax(np.abs(lm))]) - 1):+.0f}% ({nm(int(np.argmax(np.abs(lm))))})")
