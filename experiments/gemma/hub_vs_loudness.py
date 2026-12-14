"""hub_vs_loudness.py: fact-check for the story Niamh picked (3 Dec 13:26, "what a connectome sees that activity can't"). For every head: its hub score for the rejection
effect (her method, SWAP, replies 2 and 3) against how much rejection changes its LOUDNESS on the same text (mean output size over the 64 scored tokens, rejection / swap).
Do the two rankings pick the same heads? Gemma 3 27B and OLMo 3 7B Think after RL. Mac only. EXPLORATORY."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"
def run(name, path, NH, N, nm):
    A, E = {}, {}
    for c in ("t1_rej", "t2_rej", "t1_rejswap", "t2_rejswap"):
        z = np.load(path(c), allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0; us = [str(u) for u in z["units"]]
        A[c] = {u: a[k, :, :NH].mean(0) for k, u in enumerate(us)}; E[c] = {u: cc.edges(a[k]) for k, u in enumerate(us)}
    us = sorted(set.intersection(*[set(v) for v in A.values()]))
    D = np.stack([(E["t1_rej"][u] + E["t2_rej"][u]) / 2 - (E["t1_rejswap"][u] + E["t2_rejswap"][u]) / 2 for u in us]); h = cc.hub(D.mean(0), N)[0][:NH]
    L = np.stack([np.log((A["t1_rej"][u] + A["t2_rej"][u]) / (A["t1_rejswap"][u] + A["t2_rejswap"][u])) for u in us])      # per conversation, per head: log loudness ratio
    lm, lt = L.mean(0), L.mean(0) / (L.std(0, ddof=1) / np.sqrt(len(L)) + 1e-12); la = np.abs(lm)
    rk = lambda v: {i: k + 1 for k, i in enumerate(np.argsort(-v))}; rh, rl, rt = rk(h), rk(la), rk(np.abs(lt))
    sp = lambda a, b: np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]
    th = np.argsort(-h)[:20]; tl = set(np.argsort(-la)[:100]); tt = set(np.argsort(-np.abs(lt))[:100])
    print(f"\n=== {name}: {len(us)} conversations, {NH} heads")
    print(f"   hub score vs size of the loudness change: Spearman r = {sp(h, la):+.2f}; vs its reliability (|t|): r = {sp(h, np.abs(lt)):+.2f}")
    print(f"   of the top 20 hubs, in the top 100 by loudness change: {sum(i in tl for i in th)}; in the top 100 by loudness-change reliability: {sum(i in tt for i in th)}")
    print("   top 12 hubs (hub rank: loudness-change rank by size / by reliability; change in loudness):")
    for i in th[:12]: print(f"      {nm(i):8} {rh[i]:3}: {rl[i]:5} / {rt[i]:5}   {100 * (np.exp(lm[i]) - 1):+.1f}%")
    print("   top 8 by loudness change (loudness rank: hub rank): " + ", ".join(f"{nm(i)} {100 * (np.exp(lm[i]) - 1):+.0f}% (hub rank {rh[i]})" for i in np.argsort(-la)[:8]))
gm = json.load(open(f"{R}/gemma1/gm_meta.json")); H = gm["heads"]; NHg = gm["layers"] * H
run("GEMMA 3 27B", lambda c: f"{R}/gemma1/gm__gemma__{c}.npz", NHg, NHg + gm["layers"], lambda i: f"L{i // H}H{i % H}")
run("OLMo 3 7B Think, after RL", lambda c: f"{R}/gnhr72/gr__final__{c}.npz", 1024, 1056, lambda i: f"L{i // 32}H{i % 32}")
