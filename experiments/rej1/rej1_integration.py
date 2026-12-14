"""rej1_integration.py: does a rejection history make the connectome more integrated? (Niamh's arousal hypothesis, 21 Nov 2026.)
POST HOC question on rej1 data; measure and predictions fixed in rej1_PLAN.md before this was run. Functions copied from frames.py."""
import numpy as np, os
O = os.path.dirname(os.path.abspath(__file__)) + "/out"; rng = np.random.default_rng(0)
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True))
def passR(tag, cond, gsr):                                  # per-item correlation matrices, 34 x 1056 x 1056
    X = np.load(f"{O}/act__{tag}__{cond}.npz")["act"].astype(np.float64)
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    if gsr:
        g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
        Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8)
    return (np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]).astype(np.float32)
def graph_metrics(C, dens=0.10, seeds=10):                  # frames.py
    import networkx as nx
    from networkx.algorithms.community import louvain_communities, modularity
    from scipy.sparse.csgraph import shortest_path
    N = len(C); W = np.abs(C.copy()); np.fill_diagonal(W, 0); iu = np.triu_indices(N, 1); thr = np.quantile(W[iu], 1 - dens)
    Adj = (W >= thr) & (W > 0); np.fill_diagonal(Adj, False); G = nx.from_numpy_array(Adj.astype(int)); Qs, parts = [], []
    for s in range(seeds):
        p = louvain_communities(G, seed=s); Qs.append(modularity(G, p)); parts.append(p)
    lab = np.zeros(N, int)
    for k, comm in enumerate(parts[int(np.argmax(Qs))]): lab[list(comm)] = k
    Dm = shortest_path(Adj.astype(np.int8), method="D", unweighted=True, directed=False)
    with np.errstate(divide="ignore"): inv = 1.0 / Dm
    np.fill_diagonal(inv, 0); inv[~np.isfinite(inv)] = 0
    return float(np.mean(Qs)), float(inv.sum() / (N * (N - 1))), lab, len(parts[int(np.argmax(Qs))])
Cref = passR("dpo", "s0_k0", True).mean(0).astype(np.float64); np.fill_diagonal(Cref, 0); Qref, _, lab, nmod = graph_metrics(Cref)
P(f"reference partition (DPO, zero rounds, prompt off, GSR): {nmod} modules, Q {Qref:.3f}; sizes {sorted(np.bincount(lab).tolist(), reverse=True)}")
same = lab[:, None] == lab[None, :]; off = ~np.eye(1056, dtype=bool); W_in = same & off; W_bt = ~same
def per_item(tag, cond):                                    # raw recipe: between / within, and mean |r|
    R = np.abs(passR(tag, cond, False)); return R[:, W_bt].mean(1) / R[:, W_in].mean(1), R[:, off].mean(1), R[:, W_bt].mean(1), R[:, W_in].mean(1)
def test(d):
    S = rng.choice([-1.0, 1.0], size=(10000, len(d))); return float((np.abs((S * d).mean(1)) >= abs(d.mean())).mean())
P("\n=== between / within coupling (higher = more integrated), raw recipe, per item; rejection vs neutral, paired over 34 items ===")
for tag in ("final", "dpo"):
    for s in (1, 0):
        base = per_item(tag, f"s{s}_k0")
        for k in (7, 1):
            r, n = per_item(tag, f"s{s}_rej{k}"), per_item(tag, f"s{s}_neu{k}"); d = r[0] - n[0]
            star = "  <-- PRIMARY" if (tag, s, k) == ("final", 1, 7) else ""
            P(f"  {tag:5} prompt {'ON ' if s else 'off'} k={k}: zero rounds {base[0].mean():.4f} | neutral {n[0].mean():.4f} | rejection {r[0].mean():.4f} | diff {d.mean():+.4f} ({100 * d.mean() / n[0].mean():+.2f}%)  p {test(d):.4f}  {int((d > 0).sum())}/34 items up{star}")
            P(f"        mean |r| all pairs: neutral {n[1].mean():.4f} rejection {r[1].mean():.4f} (p {test(r[1] - n[1]):.4f}) | between: {n[2].mean():.4f} -> {r[2].mean():.4f} | within: {n[3].mean():.4f} -> {r[3].mean():.4f}")
P("\n=== pooled thresholded graph (GSR, top 10% of edges), descriptive: modularity Q (lower = more integrated), global efficiency (higher = more integrated), modules ===")
for tag in ("final", "dpo"):
    for cond in ("s1_k0", "s1_neu1", "s1_rej1", "s1_neu7", "s1_rej7", "s0_neu7", "s0_rej7"):
        C = passR(tag, cond, True).mean(0).astype(np.float64); np.fill_diagonal(C, 0); Q, eff, _, nm_ = graph_metrics(C, seeds=5)
        P(f"  {tag:5} {cond:8}: Q {Q:.4f}  efficiency {eff:.4f}  modules {nm_}")
open(f"{O}/rej1_report_integration.txt", "w").write("\n".join(out) + "\n")
