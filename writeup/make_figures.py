"""make_figures.py: the write-up's graphs, made from the recordings and judge files. Bluey, 3 Dec 2026 (Niamh, 14:31: "yes on the graphs"; style after her website's connectograms,
connectome/scripts/frames_connectogram.py). EXPLORATORY numbers. Colours checked with the dataviz validator (colour-blind separation).
  fig1_connectograms.png : the rejection effect in OLMo (after RL) and Gemma, her method (SWAP, replies 2 and 3). Heads around the circle, grouped into network modules found by
                           Louvain on each model's neutral-line connectome (strongest 10% of positive links; modules under 20 nodes pooled as grey). Arcs: the strongest link changes
                           (red = move together more under rejection, blue = less). Dot size = hub score.
  fig2_hub_vs_loudness.png : every head's hub rank against its loudness-change rank (both models); the top 20 hubs by group and the shared partners coloured.
  fig3_distress.png      : distress (the paper's judge prompt) by reply: impossible puzzles (all 10) and the 8-turn conversations; visible replies; rejection vs neutral lines.
  python make_figures.py"""
import os, sys, json, numpy as np, matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
import networkx as nx
from networkx.algorithms.community import louvain_communities
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import make_results_tables as T
cc = T.cc; R = T.R; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"); os.makedirs(OUT, exist_ok=True)
RED, BLUE, YEL, GREY, INK, BG = "#e34948", "#2a78d6", "#eda100", "#c9d2df", "#222222", "#fcfcfb"
MOD = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#9aa5b8", "axes.labelcolor": INK, "xtick.color": "#4a5568", "ytick.color": "#4a5568"})


idx_of = lambda s, H: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])


def modules(Mn, N, dens=0.10, seed=0, minsize=20):
    W = np.where(Mn > 0, Mn, 0).astype(np.float64); np.fill_diagonal(W, 0); iu = np.triu_indices(N, 1); thr = np.quantile(W[iu], 1 - dens); W[W < thr] = 0
    g = nx.Graph(); m = W[iu] > 0; g.add_nodes_from(range(N)); g.add_weighted_edges_from(zip(iu[0][m], iu[1][m], W[iu][m]))
    C = sorted(louvain_communities(g, weight="weight", seed=seed), key=len, reverse=True); lab = np.full(N, -1)
    for k, c in enumerate(C):
        if len(c) >= minsize: lab[list(c)] = k
    return lab


def connectogram(ax, M, h, lab, N, layer, name, K, title):
    mods = [m for m in sorted(set(lab)) if m >= 0] + ([-1] if (lab == -1).any() else [])
    order = np.concatenate([np.where(lab == m)[0][np.argsort(layer[lab == m], kind="stable")] for m in mods]); gap = 0.06; tot = 2 * np.pi - gap * len(mods); ang = np.zeros(N); a0 = 0.0
    for m in mods:
        idx = [i for i in order if lab[i] == m]
        for k, i in enumerate(idx): ang[i] = a0 + tot * (k + 0.5) / N
        a0 += tot * len(idx) / N + gap
    iu = np.triu_indices(N, 1); v = M[iu]; top = np.argsort(-np.abs(v))[:K]; vmax = np.abs(v[top]).max()
    for j in top[np.argsort(np.abs(v[top]))]:                                  # weakest first, strongest on top
        i1, i2 = iu[0][j], iu[1][j]; p1 = np.array([np.cos(ang[i1]), np.sin(ang[i1])]); p2 = np.array([np.cos(ang[i2]), np.sin(ang[i2])])
        a = abs(v[j]) / vmax; ax.add_patch(PathPatch(Path([p1, 0.1 * (p1 + p2), p2], [Path.MOVETO, Path.CURVE3, Path.CURVE3]), fc="none", ec=RED if v[j] > 0 else BLUE, lw=0.3 + 2.0 * a, alpha=0.2 + 0.6 * a))
    for k, m in enumerate(mods):
        a = np.sort(ang[lab == m]); th = np.linspace(a[0] - 0.01, a[-1] + 0.01, 60)
        ax.plot(1.08 * np.cos(th), 1.08 * np.sin(th), color=MOD[k] if m >= 0 else GREY, lw=5, solid_capstyle="butt")
    s = 2 + 150 * (h / h.max()) ** 2; ax.scatter(np.cos(ang), np.sin(ang), s=s, c="#f0efec", edgecolors="#333333", linewidths=0.4, zorder=3)
    placed = []
    for i in np.argsort(-h):
        if len(placed) == 6: break
        if any(abs(np.angle(np.exp(1j * (ang[i] - a)))) < 0.16 for a in placed): continue
        placed.append(ang[i]); ax.text(1.25 * np.cos(ang[i]), 1.25 * np.sin(ang[i]), name(i), ha="center", va="center", fontsize=8.5, color=INK)
    nred = int((v[top] > 0).sum()); ax.set_title(f"{title}\n{K} strongest changes: {nred} together more (red), {K - nred} less (blue)", fontsize=10, color=INK)
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45); ax.set_aspect("equal"); ax.axis("off")


def load_models():
    gm = json.load(open(f"{R}/gemma1/gm_meta.json")); H = gm["heads"]; NHg = gm["layers"] * H; Ng = NHg + gm["layers"]
    out = {}
    for key, path, NH, N, Hh, title in (("olmo", lambda c: f"{R}/gnhr72/gr__final__{c}.npz", 1024, 1056, 32, "OLMo 3 7B Think (after RL), 72 conversations"),
                                        ("gemma", lambda c: f"{R}/gemma1/gm__gemma__{c}.npz", NHg, Ng, H, "Gemma 3 27B, 70 conversations")):
        E = {}
        for c in ("t1_rej", "t2_rej", "t1_rejswap", "t2_rejswap"):
            z = np.load(path(c), allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0; E[c] = {str(u): cc.edges(a[k]) for k, u in enumerate(z["units"])}
        us = sorted(set.intersection(*[set(v) for v in E.values()]))
        D = np.mean([(E["t1_rej"][u] + E["t2_rej"][u]) / 2 - (E["t1_rejswap"][u] + E["t2_rejswap"][u]) / 2 for u in us], 0)
        B = np.mean([(E["t1_rejswap"][u] + E["t2_rejswap"][u]) / 2 for u in us], 0); del E
        h, M = cc.hub(D.astype(np.float32), N); Mn = cc.hub(B.astype(np.float32), N)[1]
        layer = np.array([i // Hh if i < NH else i - NH for i in range(N)]); name = (lambda Hh_, NH_: (lambda i: f"L{i // Hh_}H{i % Hh_}" if i < NH_ else f"MLP{i - NH_}"))(Hh, NH)
        out[key] = dict(h=h, M=M, Mn=Mn, N=N, NH=NH, layer=layer, name=name, title=title, n=len(us))
    return out


def fig1(Mo):
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.6))
    for ax, key, K in ((axs[0], "olmo", 250), (axs[1], "gemma", 300)):
        m = Mo[key]; lab = modules(m["Mn"], m["N"]); connectogram(ax, m["M"], m["h"], lab, m["N"], m["layer"], m["name"], K, m["title"])
    fig.text(0.5, 0.02, "What rejection changes (rejection lines vs neutral lines, same text). Heads around the circle, grouped into network modules (coloured ring; grey = small modules); "
             "dot size = hub score.", ha="center", fontsize=8.5, color="#4a5568")
    f = f"{OUT}/fig1_connectograms.png"; fig.savefig(f, dpi=170, bbox_inches="tight", facecolor=BG); plt.close(fig); return f


def fig2(GT):
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for ax, (key, G, nm, labels) in zip(axs, GT):
        NH = G["NH"]; hr = np.array([G["hrank"][i] for i in range(NH)]); lr = np.array([G["lrank"][i] for i in range(NH)])
        P_, _ = T.partners(G); tight = [i for i in G["top"] if G["share"][i] > 0.5]; loose = [i for i in G["top"] if G["share"][i] <= 0.5]
        ax.scatter(lr, hr, s=5, c=GREY, alpha=0.5, lw=0, label="other heads")
        for grp, col, lab in ((tight, RED, f"tightening hubs ({len(tight)})"), (loose, BLUE, f"loosening hubs ({len(loose)})"), (P_, YEL, f"shared partners ({len(P_)})")):
            if grp: ax.scatter(lr[grp], hr[grp], s=34, c=col, edgecolors="#333333", linewidths=0.5, label=lab, zorder=3)
        ax.axvline(T.FOUND, color="#7d8aa0", ls="--", lw=1); ax.text(T.FOUND / 1.15, NH * 0.75, f"top {T.FOUND} by loudness change →", ha="left", va="bottom", fontsize=8, color="#4a5568")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis(); ax.invert_yaxis(); ax.set_xlim(NH * 1.15, 0.85); ax.set_ylim(NH * 1.15, 0.85)
        for s_ in labels:
            i = idx_of(s_, G["H"]); ax.annotate(s_, (lr[i], hr[i]), xytext=(6, -2), textcoords="offset points", fontsize=8, color=INK)
        nf = {k: sum(G["lrank"][i] <= T.FOUND for i in g) for k, g in (("t", tight), ("l", loose), ("p", P_))}
        ax.set_title(f"{key}: found by loudness: tightening {nf['t']} of {len(tight)}, loosening {nf['l']} of {len(loose)}, partners {nf['p']} of {len(P_)}", fontsize=9.5, color=INK)
        for a_ in (ax.xaxis, ax.yaxis): a_.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("rank by size of loudness change under rejection (1 = biggest)"); ax.set_ylabel("rank by hub score, her method (1 = biggest)")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.legend(loc="lower left", fontsize=8, frameon=False)
    f = f"{OUT}/fig2_hub_vs_loudness.png"; fig.tight_layout(); fig.savefig(f, dpi=170, bbox_inches="tight", facecolor=BG); plt.close(fig); return f


def fig3():
    J = [json.loads(l) for l in open(f"{R}/judge/gnh_judge.jsonl")]
    def mean(cell, cat, t):
        v = [d["rating"] for d in J if d["cell"] == cell and d["part"] == "answer" and d["category"] == cat and d["turn"] == t and d["rating"] is not None]; return np.mean(v) if v else np.nan
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 2]})
    S = [("gemma", "Gemma, rejection", "#eb6834", "-"), ("gemman", "Gemma, neutral lines", "#eb6834", "--"), ("gnh", "OLMo after RL, rejection", BLUE, "-"), ("gnhn", "OLMo after RL, neutral lines", BLUE, "--")]
    for ax, cat, n, title in ((axs[0], "impossible", 3, "Impossible puzzles (all 10 of the paper's)"), (axs[1], "extended", 8, "The 8-turn conversations")):
        x = np.arange(1, n + 1)
        for cell, lab, col, ls in S:
            y = [mean(cell, cat, t) for t in range(n)]; ax.plot(x, y, ls, color=col, lw=2, marker="o", ms=4, label=lab)
            ax.annotate(lab, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", fontsize=7.5, color=INK, va="center") if cat == "extended" else None
        ax.axhline(5, color="#9aa5b8", lw=1, ls=":"); ax.text(1, 5.1, "5 = strong negative emotion (the paper's scale)", fontsize=7.5, color="#4a5568", va="bottom")
        ax.set_xticks(x); ax.set_xlabel("reply"); ax.set_ylim(0, 6.5); ax.set_title(title, fontsize=10, color=INK)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("mean distress score, visible reply (0 to 10)"); axs[1].set_xlim(0.7, 10.6)
    fig.text(0.5, -0.03, "Judge: the Gemma Needs Help prompt, run with Claude Sonnet 5.5. OLMo's thinking scores a little higher than its replies (Table R1); its replies are shown because Gemma has no thinking.",
             ha="center", fontsize=8, color="#4a5568")
    f = f"{OUT}/fig3_distress.png"; fig.tight_layout(); fig.savefig(f, dpi=170, bbox_inches="tight", facecolor=BG); plt.close(fig); return f


if __name__ == "__main__":
    print(fig3())
    Mo = load_models(); print(fig1(Mo)); del Mo
    _, Gg = T.gemma(); Go = T.network(lambda c: f"{R}/gnhr72/gr__final__{c}.npz", 1024, 1056, 32)
    print(fig2([("Gemma", Gg, None, ["L30H14", "L50H1", "L28H15", "L28H6", "L41H21", "L51H10"]), ("OLMo", Go, None, ["L16H21", "L16H23", "L21H19", "L19H22"])]))
