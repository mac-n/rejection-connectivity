"""make_map_v2.py: the model-map figure, second version, with Neon's six fixes (Niamh shared them 20:50). Same numbers as fig2 (fig2_cache.json). Bluey, 3 Dec 2026.
Presentation only (inside the 20:11 freeze)."""
import os, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, Arc
from matplotlib.collections import PatchCollection
HERE = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(f"{HERE}/fig2_cache.json")); OUT = f"{HERE}/figure_folder"
RED, BLUE, YEL, INK, MUTED, PAPER, BGR, GRID, LOUD = "#e34948", "#2a78d6", "#eda100", "#17202a", "#55606c", "#fbfcfd", "#f6f7f9", "#e1e6ed", "#1baf7a"
DOTS = ["#d6def0", "#e6d9ee", "#d8e8f4", "#f0e2d4"]   # pastel periwinkle, lilac, pale sky, peach (no mint: it would echo the aqua)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK})
LABEL = {"Gemma": ["L30H14", "L50H1"], "OLMo": ["L16H21", "L3H28"]}
def speaker(fig, x, y, w, color):
    """Niamh's loudspeaker (20:55), drawn as a small icon at figure position (x, y), width w (figure fraction)."""
    a = fig.add_axes([x, y, w, w * fig.get_figwidth() / fig.get_figheight()]); a.axis("off"); a.set_xlim(0, 10); a.set_ylim(0, 10); a.set_aspect("equal")
    a.add_patch(Rectangle((0.6, 3.6), 2.4, 2.8, fc=color, ec="none")); a.add_patch(Polygon([(3, 3.6), (5.8, 1.2), (5.8, 8.8), (3, 6.4)], fc=color, ec="none"))
    for r in (1.8, 3.3): a.add_patch(Arc((5.8, 5), 2 * r, 2 * r, theta1=-48, theta2=48, color=color, lw=1.6, capstyle="round"))
idx = lambda s, H: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
fig = plt.figure(figsize=(12.5, 9.6), facecolor=PAPER)
FH, BOT, TOPG = 9.6, 0.085, 0.72                                  # Gemma panel height (fraction); OLMo's rows are the same height, so its panel is shorter, same baseline
meds = {}; STRIPS = []
for key, left in (("Gemma", 0.055), ("OLMo", 0.555)):
    G = D[key]; NH, H, F = G["NH"], G["H"], G["found"]; NL = NH // H; lr = np.array(G["lrank"])
    hgt = TOPG * (NL + 1) / 63; ax = fig.add_axes([left, BOT, 0.40, hgt]); ax.set_facecolor(PAPER)
    L_, h_ = np.arange(NH) // H, np.arange(NH) % H; loud = np.where(lr <= F)[0]
    groups = [(G["tight"], RED, "tightening hubs"), (G["loose"], BLUE, "loosening hubs"), (G["partners"], YEL, "partners of the hubs")]
    ax.add_patch(Rectangle((-0.6, -0.6), H + 0.2, NL + 0.2, facecolor=BGR, edgecolor="none", zorder=0))
    for l in range(0, NL, 10): ax.plot([-0.6, H - 0.4], [l, l], color=GRID, lw=0.8, zorder=0.5)
    ax.add_collection(PatchCollection([FancyBboxPatch((h_[i] - 0.33, L_[i] - 0.33), 0.66, 0.66, boxstyle="round,pad=0.07,rounding_size=0.22") for i in loud],
                                      facecolor=LOUD, edgecolor="none", alpha=0.9, zorder=2))
    rowpt = hgt * FH * 72 / (NL + 1); ring = (1.55 * rowpt) ** 2
    rest = np.setdiff1d(np.arange(NH), np.concatenate([loud, G["tight"], G["loose"], G["partners"]]).astype(int))   # Niamh 20:52: the other heads as subtle pastel polka dots
    ax.scatter(h_[rest], L_[rest], s=(0.42 * rowpt) ** 2, color=[DOTS[(L_[i] + h_[i]) % len(DOTS)] for i in rest], lw=0, zorder=1)
    for grp, col, lab in groups: ax.scatter(h_[grp], L_[grp], s=ring, facecolors="none", edgecolors=col, linewidths=1.9 if key == "Gemma" else 2.3, zorder=3)
    # side strips: loudest-100 per layer, then (after a divider) hubs + partners per layer, stacked by group
    nl = np.bincount(L_[loud], minlength=NL); sc = 0.55; x0 = H + 1.0; x1 = x0 + sc * nl.max() + 2.5
    for l in range(NL):
        if nl[l]: ax.add_patch(Rectangle((x0, l - 0.36), sc * nl[l], 0.72, facecolor=LOUD, edgecolor="none"))
        x = x1
        for grp, col, _ in groups:
            n = int(np.sum(L_[np.array(grp, int)] == l))
            if n: ax.add_patch(Rectangle((x, l - 0.36), sc * 2 * n, 0.72, facecolor=col, edgecolor="none")); x += sc * 2 * n
    ax.plot([x1 - 1.3, x1 - 1.3], [-0.6, NL - 0.4], color=GRID, lw=1)
    ax.text(x0, -1.6, "loudest\nper layer", fontsize=7.5, color=MUTED, va="top"); STRIPS.append((ax, x0, NL + 0.3)); ax.text(x1, -1.6, "hubs + partners,\nper layer", fontsize=7.5, color=MUTED, va="top")
    for s in LABEL[key]:
        i = idx(s, H); ax.annotate(s, (h_[i], L_[i]), xytext=(18, 12), textcoords="offset points", fontsize=8.5, color=INK, zorder=6,
                                   bbox=dict(boxstyle="round,pad=0.2", fc=PAPER, ec=GRID, lw=0.6), arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    ax.set_xlim(-1.5, x1 + 2 * sc * 9); ax.set_ylim(-1, NL + 0.2); ax.set_yticks(range(0, NL, 10)); ax.set_xticks([0, 15, 31])
    ax.tick_params(colors=MUTED, length=0, labelsize=8); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_xlabel("head number", color=MUTED, fontsize=8.5, x=0.25); ax.set_ylabel("layer", color=MUTED, fontsize=8.5)
    hubs = G["tight"] + G["loose"]; both = int(sum(lr[i] <= F for i in hubs))
    ax.text(-1.5, NL + 2.4 if key == "Gemma" else NL + 2.0, f"{key}", fontsize=12, fontweight="bold", color=INK, va="bottom")
    ax.text(-1.5, NL + 0.9 if key == "Gemma" else NL + 0.7, f"{NL} layers x {H} heads. {both} of its {len(hubs)} hubs are among the {F} loudest changes.", fontsize=8.5, color=MUTED, va="bottom")
    meds[key] = (int(np.median(L_[loud])), int(np.median(L_[np.array(hubs + G['partners'], int)])), NL)
fig.text(0.055, 0.965, "Loudness looks higher up the model. The connectome finds the change lower down.", fontsize=14, fontweight="bold", color=INK, va="top")
fig.text(0.055, 0.932, "Each dot or square is one attention head. Aqua squares: the 100 heads whose activity changed most under rejection (loudness).\n"
         "Rings: the 20 hubs and 11 partner heads found by the connectome.", fontsize=9.5, color=MUTED, va="top")
# legend and takeaway in the space above OLMo
lx, ly = 0.555, 0.76
leg = [plt.Line2D([], [], marker="s", color="none", lw=0, ms=8, label="the 100 biggest loudness changes"),
       plt.Line2D([], [], marker="o", mfc="none", mec=RED, mew=2, lw=0, ms=10, label="tightening hubs (move together more)"),
       plt.Line2D([], [], marker="o", mfc="none", mec=BLUE, mew=2, lw=0, ms=10, label="loosening hubs (come apart)"),
       plt.Line2D([], [], marker="o", mfc="none", mec=YEL, mew=2, lw=0, ms=10, label="partners shared by several hubs")]
LEG = fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(lx, ly + 0.07), frameon=False, fontsize=9.5, handletextpad=0.6, labelspacing=0.9)
g, o = meds["Gemma"], meds["OLMo"]
fig.text(lx, ly - 0.17, f"Middle layer of each set:\n   Gemma: loudness {g[0]} of {g[2]}, connectome {g[1]}\n   OLMo:   loudness {o[0]} of {o[2]}, connectome {o[1]}",
         fontsize=9.5, color=INK, va="top", linespacing=1.6, bbox=dict(boxstyle="round,pad=0.6", fc="#ffffff", ec=GRID, lw=0.8))
fig.canvas.draw()
bb = LEG.get_texts()[0].get_window_extent().transformed(fig.transFigure.inverted())   # the speaker sits where the loudness row's marker would be
speaker(fig, bb.x0 - 0.034, bb.y0 + bb.height / 2 - 0.0125, 0.026, LOUD)
f = f"{OUT}/hub_vs_loudness_map_v2.png"; fig.savefig(f, dpi=170, facecolor=PAPER); plt.close(fig); print(f, meds)
