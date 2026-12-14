"""participation.py: participation coefficient of Gemma heads (Guimera & Amaral 2005), neutral reading vs rejection. Niamh 13:22: "check its participation coefficient?" Mac only. EXPLORATORY.
# GAP NAMED TO NIAMH (13:24): her method has no modules. Used here, the usual neuroscience route: modules found by Louvain on the NEUTRAL-line connectome (mean over 70 conversations,
#   replies 2 and 3, positive links, strongest 10% kept), then PC_i = 1 - sum over modules of (strength of i into module s / total strength of i)^2, on each condition's own
#   strongest-10% graph, with the SAME modules. Robustness: other densities (5%, 20%) and other Louvain seeds. Odd/even conversations for the change.
  python participation.py [HEAD ...]"""
import sys, os, json, numpy as np, networkx as nx
from networkx.algorithms.community import louvain_communities
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gemma1"; gm = json.load(open(f"{R}/gm_meta.json")); NL, H = gm["layers"], gm["heads"]; NH = NL * H; N = NH + NL
nm = lambda i: f"L{i // H}H{i % H}" if i < NH else f"MLP{i - NH}"; idx = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
SHOW = [idx(s) for s in (sys.argv[1:] or ["L28H15"])]; HUBS = [idx(s) for s in ("L30H14", "L50H1", "L51H10", "L28H27", "L41H21", "L28H6")]
def edges(c):
    z = np.load(f"{R}/gm__gemma__{c}.npz", allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0; return {str(u): cc.edges(a[k]) for k, u in enumerate(z["units"])}
E = {c: edges(c) for c in ("t1_rej", "t2_rej", "t1_rejswap", "t2_rejswap")}; us = sorted(set.intersection(*[set(v) for v in E.values()]))
rej = np.stack([(E["t1_rej"][u] + E["t2_rej"][u]) / 2 for u in us]); neu = np.stack([(E["t1_rejswap"][u] + E["t2_rejswap"][u]) / 2 for u in us]); del E
full = lambda v: cc.hub(v.astype(np.float32), N)[1]
def graph(M, dens):
    W = np.where(M > 0, M, 0).astype(np.float64); np.fill_diagonal(W, 0); iu = np.triu_indices(N, 1); thr = np.quantile(W[iu], 1 - dens); W[W < thr] = 0; return W
def modules(W, seed):
    G = nx.Graph(); iu = np.triu_indices(N, 1); m = W[iu] > 0; G.add_nodes_from(range(N)); G.add_weighted_edges_from(zip(iu[0][m], iu[1][m], W[iu][m]))
    C = louvain_communities(G, weight="weight", seed=seed); lab = np.empty(N, int)
    for k, c in enumerate(sorted(C, key=len, reverse=True)): lab[list(c)] = k
    return lab
def pc(W, lab):
    k = W.sum(1); ks = np.stack([W[:, lab == s].sum(1) for s in range(lab.max() + 1)], 1)
    with np.errstate(invalid="ignore", divide="ignore"): p = 1 - ((ks / k[:, None]) ** 2).sum(1)
    return np.nan_to_num(p), ks
rank = lambda v, i: int((v[:NH] > v[i]).sum()) + 1
Mn, Mr = full(neu.mean(0)), full(rej.mean(0)); half = {h: (full(neu[h::2].mean(0)), full(rej[h::2].mean(0))) for h in (0, 1)}
print(f"Gemma, {len(us)} conversations, {N} nodes. PC = how evenly a node's links spread across modules (0 = all in one module, near 1 = spread evenly). Ranks are among {NH} heads.")
for dens, seed in ((0.10, 0), (0.10, 1), (0.10, 2), (0.05, 0), (0.20, 0)):
    Wn = graph(Mn, dens); lab = modules(Wn, seed); pn, ksn = pc(Wn, lab); Wr = graph(Mr, dens); pr, ksr = pc(Wr, lab); dp = pr - pn
    dh = [pc(graph(half[h][1], dens), lab)[0] - pc(graph(half[h][0], dens), lab)[0] for h in (0, 1)]
    sizes = np.bincount(lab); print(f"\n=== density {dens:.0%}, Louvain seed {seed}: {lab.max() + 1} modules (largest: {', '.join(map(str, sizes[:8]))}); change in PC odd vs even conversations, all heads: r = {np.corrcoef(dh[0][:NH], dh[1][:NH])[0, 1]:+.2f}")
    for i in SHOW + [h for h in HUBS if h not in SHOW]:
        top = lambda ks: ", ".join(f"m{s} {ks[i, s] / ks[i].sum():.0%}" for s in np.argsort(-ks[i])[:4] if ks[i].sum() > 0)
        print(f"   {nm(i):7} module m{lab[i]:<2} PC neutral {pn[i]:.2f} (rank {rank(pn, i):4}) -> rejection {pr[i]:.2f} (rank {rank(pr, i):4}); change {dp[i]:+.2f} (rank {rank(dp, i):4}; odd {dh[0][i]:+.2f} / even {dh[1][i]:+.2f})"
              + (f"\n           its links by module, neutral: {top(ksn)} | rejection: {top(ksr)}" if i in SHOW else ""))
    print("   where the top hubs sit: " + ", ".join(f"{nm(h)} m{lab[h]}" for h in HUBS) + f"; L28H15's module m{lab[SHOW[0]]} also holds {int((lab == lab[SHOW[0]]).sum()) - 1} other nodes")
