"""make_fig2_alt.py: two new versions of the hub-vs-loudness figure (Niamh 20:18: "can we try versions of both 1 and 2? ... for the 1st one im imagining something like
the incel hypergamy chart lol"). Same numbers as fig2 (fig2_cache.json). Bluey, 3 Dec 2026.
  ladders: every head ranked twice, by her method (left) and by loudness change (right), same scale; the top hubs and partners drawn as coloured lines.
  map:     the whole model as a grid (layer x head); the 100 loudest changes filled, the hubs and partners ringed."""
import os, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig2_cache.json"))); OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figure_folder")
RED, BLUE, YEL, INK, MUTED, BG, RAIL, LOUD = "#e34948", "#2a78d6", "#eda100", "#222222", "#5a6577", "#fcfcfb", "#d5dbe4", "#4a5568"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK})
NAMES = {"Gemma": ["L30H14", "L50H1", "L51H10", "L41H21", "L28H6", "L28H15"], "OLMo": ["L16H21", "L16H23", "L21H19", "L19H22"]}
idx = lambda s, H: int(s[1:].split("H")[0]) * H + int(s.split("H")[1]); nm = lambda i, H: f"L{i // H}H{i % H}"
def groups(G): return [(G["tight"], RED, "tightening hubs"), (G["loose"], BLUE, "loosening hubs"), (G["partners"], YEL, "partners of the hubs")]

# ---------- 1. LADDERS ----------
fig, axs = plt.subplots(1, 2, figsize=(12, 7.2), facecolor=BG)
for ax, key in zip(axs, ("Gemma", "OLMo")):
    G = D[key]; NH, H, F = G["NH"], G["H"], G["found"]; hr, lr = np.array(G["hrank"]), np.array(G["lrank"]); y = lambda r: 1 - (r - 1) / (NH - 1)
    ax.set_facecolor(BG); ax.set_xlim(-0.55, 1.55); ax.set_ylim(-0.04, 1.08); ax.axis("off")
    for x in (0, 1): ax.plot([x, x], [0, 1], color=RAIL, lw=6, solid_capstyle="round", zorder=1)
    ax.fill_between([0.93, 1.52], y(F), 1.0, color="#e8ecf3", zorder=0, lw=0); ax.fill_between([0.985, 1.015], y(F), 1, color=LOUD, zorder=2, lw=0)
    ax.fill_between([-0.015, 0.015], y(20), 1, color=INK, zorder=2, lw=0)
    rng = np.random.default_rng(0); other = [i for i in range(NH) if i not in set(G["tight"] + G["loose"] + G["partners"])]
    for i in rng.choice(other, 400, replace=False): ax.plot([0, 1], [y(hr[i]), y(lr[i])], color="#9aa5b8", lw=0.4, alpha=0.18, zorder=1)
    found = {}
    for grp, col, lab in groups(G):
        found[lab] = sum(lr[i] <= F for i in grp)
        for i in grp:
            ax.plot([0, 1], [y(hr[i]), y(lr[i])], color=col, lw=1.7, alpha=0.85, zorder=3, solid_capstyle="round")
            ax.scatter([1], [y(lr[i])], s=22, color=col, edgecolors="white", linewidths=0.6, zorder=4)
    hubs = G["tight"] + G["loose"]; lab = sorted(hubs, key=lambda i: hr[i])[:2] + sorted(hubs, key=lambda i: -lr[i])[:2] + [idx(s, H) for s in NAMES[key][:1]]
    lab = sorted(set(lab), key=lambda i: lr[i]); ys = []
    for i in lab:
        yy = y(lr[i]) - 0.045 if ys and abs(y(lr[i]) - ys[-1]) < 0.035 else y(lr[i]); ys.append(yy)
        ax.annotate(f"{nm(i, H)}  #{lr[i]}", (1, y(lr[i])), xytext=(1.06, yy - 0.012 if yy > y(F) - 0.01 else yy), textcoords="data", va="center", fontsize=8.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5) if abs(yy - y(lr[i])) > 0.01 else None)
    ax.text(-0.04, 1.0, "its top\nheads", ha="right", va="top", fontsize=8.5, color=INK)
    ax.text(0, 1.035, "YOUR METHOD\npartnerships change", ha="center", va="bottom", fontsize=9, color=INK, linespacing=1.3)
    ax.text(1, 1.035, "LOUDNESS\nactivity changes", ha="center", va="bottom", fontsize=9, color=INK, linespacing=1.3)
    ax.text(1.22, 1.005, f"shaded: loudness top {F},\nwhere you'd look", ha="left", va="bottom", fontsize=7.5, color=LOUD)
    for x in (0, 1): ax.text(x, -0.025, f"#{NH}", ha="center", va="top", fontsize=8, color=MUTED)
    nh = len(G["tight"]) + len(G["loose"])
    ax.set_title(f"{key}: loudness would look at {found['tightening hubs'] + found['loosening hubs']} of the {nh} hubs\nand {found['partners of the hubs']} of their {len(G['partners'])} partners",
                 fontsize=12, color=INK, pad=34)
h_ = [plt.Line2D([], [], color=c, lw=2.2, label=l) for _, c, l in groups(D["Gemma"])] + [plt.Line2D([], [], color="#9aa5b8", lw=1, alpha=0.6, label="other heads (a sample)")]
fig.legend(handles=h_, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.text(0.5, 0.005, "Each line is one attention head, ranked twice among all heads (rank 1 at the top). Same scale on both sides.", ha="center", fontsize=8.5, color=MUTED)
fig.subplots_adjust(left=0.04, right=0.96, top=0.86, bottom=0.08, wspace=0.25)
f1 = f"{OUT}/hub_vs_loudness_ladders.png"; fig.savefig(f1, dpi=170, facecolor=BG); plt.close(fig)

# ---------- 2. MAP ----------
fig = plt.figure(figsize=(11, 9.2), facecolor=BG); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.28)
for k, key in enumerate(("Gemma", "OLMo")):
    G = D[key]; NH, H, F = G["NH"], G["H"], G["found"]; NL = NH // H; lr = np.array(G["lrank"]); ax = fig.add_subplot(gs[k]); ax.set_facecolor(BG)
    L_, h_ = np.arange(NH) // H, np.arange(NH) % H; loud = lr <= F
    ax.scatter(h_[~loud], L_[~loud], marker="s", s=14 if key == "Gemma" else 30, color="#e6eaf0", lw=0, zorder=1)
    ax.scatter(h_[loud], L_[loud], marker="s", s=14 if key == "Gemma" else 30, color=LOUD, lw=0, zorder=2)
    for grp, col, lab in groups(G):
        g = np.array(grp, int); ax.scatter(h_[g], L_[g], marker="o", s=70 if key == "Gemma" else 120, facecolors="none", edgecolors=col, linewidths=2.0, zorder=3)
    for s in NAMES[key]:
        i = idx(s, H); ax.annotate(s, (i % H, i // H), xytext=(8, 4) if s != "L16H21" else (-46, 6), textcoords="offset points", fontsize=8, color=INK, zorder=5,
                                   bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none", alpha=0.85))
    ax.set_xlim(-1, H + 17); ax.set_ylim(-1, NL + 3); ax.set_xticks([0, 10, 20, 31]); ax.set_aspect("equal" if key == "OLMo" else "auto")
    ax.set_xlabel("head (0 to 31)", color=MUTED); ax.set_ylabel("layer (0 = first)", color=MUTED); ax.tick_params(colors=MUTED, length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    hubs = G["tight"] + G["loose"]; both = sum(lr[i] <= F for i in hubs)
    nl = np.bincount(L_[loud], minlength=NL); nh = np.bincount(L_[np.array(hubs + G["partners"], int)], minlength=NL); sc = 0.9
    for l in range(NL):                                                     # side strip: per layer, loudest-100 count (grey, right) and hubs+partners count (red, further right)
        ax.plot([H + 0.8, H + 0.8 + sc * nl[l]], [l, l], color=LOUD, lw=2.2 if key == "Gemma" else 4, solid_capstyle="butt")
        ax.plot([H + 8.8, H + 8.8 + sc * nh[l]], [l, l], color=RED, lw=2.2 if key == "Gemma" else 4, solid_capstyle="butt")
    ax.text(H + 0.8, NL + 0.3, "loudest\nper layer", fontsize=7.5, color=LOUD, va="bottom"); ax.text(H + 8.8, NL + 0.3, "hubs +\npartners", fontsize=7.5, color=RED, va="bottom")
    ax.set_title(f"{key} ({NL} layers x {H} heads)\n{both} of {len(hubs)} hubs are among the {F} loudest changes", fontsize=11, color=INK)
leg = [plt.Line2D([], [], marker="s", color=LOUD, lw=0, ms=7, label=f"the {D['Gemma']['found']} heads whose loudness changed most"),
       plt.Line2D([], [], marker="o", mfc="none", mec=RED, mew=2, lw=0, ms=9, label="tightening hubs"), plt.Line2D([], [], marker="o", mfc="none", mec=BLUE, mew=2, lw=0, ms=9, label="loosening hubs"),
       plt.Line2D([], [], marker="o", mfc="none", mec=YEL, mew=2, lw=0, ms=9, label="partners of the hubs")]
fig.legend(handles=leg, loc="lower center", ncol=2, frameon=False, fontsize=9.5)
fig.suptitle("Where the change is, and where loudness would look", fontsize=13, color=INK, y=0.985)
fig.subplots_adjust(left=0.07, right=0.97, top=0.9, bottom=0.12)
f2 = f"{OUT}/hub_vs_loudness_map.png"; fig.savefig(f2, dpi=170, facecolor=BG); plt.close(fig)
print(f1); print(f2)
