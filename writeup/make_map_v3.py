"""make_map_v3.py: the model map, calm version (spec from another Claude, shared by Niamh 21:09: "it currently is a WE HAVE IDEAS diagram i think").
Point: the connectome finds heads that loudness misses. Same numbers as fig2 (fig2_cache.json). Bluey, 3 Dec 2026. Presentation only (inside the 20:11 freeze).
Judgement calls (told to Niamh): the spec's third ring "both" kept as our real third group, partners shared by several hubs; background dots kept but pale grey."""
import os, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.collections import PatchCollection
NOSTRIP = os.environ.get("NOSTRIP") == "1"; EYES = os.environ.get("EYES") == "1"   # Niamh 21:30: "if only we could put googly eyes on it somwhere lol"   # Niamh 21:28: "try it with just the model diagrams and leave off the bar charts?"
HERE = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(f"{HERE}/fig2_cache.json")); OUT = f"{HERE}/figure_folder"
RED, BLUE, YEL, INK, MUTED, FAINT, PAPER, GRID, LOUD, DOT = "#e34948", "#2a78d6", "#eda100", "#17202a", "#6b7480", "#9aa3ad", "#fbfcfd", "#e6e9ee", "#1baf7a", "#e3e6eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK})
LABEL = {"Gemma": ["L50H1", "L30H14"], "OLMo": ["L16H21", "L3H28"]}; idx = lambda s, H: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
W, Hf = 12.5, 7.6; fig = plt.figure(figsize=(W, Hf), facecolor=PAPER)
fig.text(0.05, 0.955, "The connectome finds heads that loudness misses", fontsize=15, fontweight="bold", color=INK, va="top")
leg = [plt.Line2D([], [], marker="s", color=LOUD, alpha=0.48, lw=0, ms=7, label="100 biggest loudness changes"),
       plt.Line2D([], [], marker="o", mfc="none", mec=RED, mew=2.2, lw=0, ms=9, label="tightening hubs"),
       plt.Line2D([], [], marker="o", mfc="none", mec=BLUE, mew=2.2, lw=0, ms=9, label="loosening hubs"),
       plt.Line2D([], [], marker="o", mfc="none", mec=YEL, mew=2.2, lw=0, ms=9, label="partners shared by several hubs")]
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Circle
class HandlerFace(HandlerBase):                                             # a googly-eyed face as a legend marker (the cameo heads)
    def create_artists(self, legend, orig, xd, yd, width, height, fontsize, trans):
        cx, cy, r = width / 2 - xd, height / 2 - yd, height * 1.0; out = [Circle((cx, cy), r, fc=RED, ec="white", lw=0.8, transform=trans)]
        for dx in (-0.37, 0.37): out += [Circle((cx + dx * r, cy + 0.2 * r), 0.32 * r, fc="white", ec=INK, lw=0.5, transform=trans), Circle((cx + dx * r + 0.08 * r, cy + 0.1 * r), 0.15 * r, fc=INK, ec="none", transform=trans)]
        return out
FACE = plt.Line2D([], [], lw=0, label="hubs we zoom in on below")
if EYES: leg.append(FACE)
LEG = fig.legend(handles=leg, handler_map={FACE: HandlerFace()}, loc="upper left", bbox_to_anchor=(0.043, 0.915), ncol=len(leg), frameon=False, fontsize=9.5 if not EYES else 9, handletextpad=0.4, columnspacing=1.8 if not EYES else 1.3)
BOT, HGT = 0.10, 0.665
for key, left in (("Gemma", 0.06), ("OLMo", 0.56)) if NOSTRIP else (("Gemma", 0.05), ("OLMo", 0.54)):
    G = D[key]; NH, H, F = G["NH"], G["H"], G["found"]; NL = NH // H; lr = np.array(G["lrank"]); L_, h_ = np.arange(NH) // H, np.arange(NH) % H
    ax = fig.add_axes([left, BOT, 0.36 if NOSTRIP else 0.42, HGT]); ax.set_facecolor(PAPER); loud = np.where(lr <= F)[0]
    groups = [(G["tight"], RED), (G["loose"], BLUE), (G["partners"], YEL)]; ringed = np.concatenate([np.array(g, int) for g, _ in groups])
    rowpt = HGT * Hf * 72 / (NL + 1); symp = HGT * Hf * 72 / 63          # symp: ONE symbol size for both models (Gemma's row height)
    rest = np.setdiff1d(np.arange(NH), np.concatenate([loud, ringed])); ax.scatter(h_[rest], L_[rest], s=(0.30 * symp) ** 2, color=DOT, lw=0, zorder=1)
    nl = np.bincount(L_[loud], minlength=NL); sc = 0.55 if key == "Gemma" else 0.7; xc = H + 1.5 + sc * nl.max(); xmax = xc + 2 * sc * 7
    xmax = H - 0.2 if NOSTRIP else xmax; xpt = (0.36 if NOSTRIP else 0.42) * W * 72 / (xmax + 1.2); spt = 0.62 * min(xpt, symp); sw, sh = spt / xpt, spt / rowpt          # truly square marks whatever the row height
    ax.add_collection(PatchCollection([FancyBboxPatch((h_[i] - sw / 2, L_[i] - sh / 2), sw, sh, boxstyle="round,pad=0,rounding_size=0.15") for i in loud],
                                      facecolor=LOUD, edgecolor="none", alpha=0.48, zorder=2))   # 0.62 (Neon) then a notch fainter (21:49) so the rings win
    rs = (1.25 * symp) ** 2
    for g, col in groups: ax.scatter(h_[g], L_[g], s=rs, facecolors="none", edgecolors=col, linewidths=1.9, zorder=3)
    # one mirrored strip: loudness to the left of the centre line, connectome (stacked by group) to the right
    for l in ([] if NOSTRIP else range(NL)):
        if nl[l]: ax.add_patch(Rectangle((xc - sc * nl[l], l - 0.34), sc * nl[l], 0.68, facecolor=LOUD, alpha=0.35, edgecolor="none"))
        x = xc
        for g, col in groups:
            n = int(np.sum(L_[np.array(g, int)] == l))
            if n: ax.add_patch(Rectangle((x, l - 0.34), 2 * sc * n, 0.68, facecolor=col, edgecolor="none")); x += 2 * sc * n
    if not NOSTRIP: ax.plot([xc, xc], [-0.6, NL - 0.4], color=FAINT, lw=0.8)
    if not NOSTRIP: ax.text(xc - 0.6, NL + 0.1, "loudness", fontsize=7.5, color=MUTED, ha="right", va="bottom")
    if not NOSTRIP: ax.text(xc + 0.6, NL + 0.1, "connectome", fontsize=7.5, color=MUTED, ha="left", va="bottom")
    for s in LABEL[key] if EYES else []:                                  # googly-eyed cameo for the labelled heads (relatives of the hub diagrams' heads)
        i = idx(s, H); col = RED if i in G["tight"] else (BLUE if i in G["loose"] else YEL); r = 1.25; ux, uy = symp / xpt, symp / rowpt   # one symp in data units
        ax.scatter([h_[i]], [L_[i]], s=rs * 1.9, color=col, edgecolors="white", linewidths=1.2, zorder=7)
        for dx in (-0.22, 0.22):
            ex = h_[i] + dx * ux * r * 1.4
            ax.scatter([ex], [L_[i] + 0.12 * uy], s=(0.55 * symp * r) ** 2, color="white", edgecolors=INK, linewidths=0.6, zorder=8)
            ax.scatter([ex + 0.05 * ux * r], [L_[i] + 0.05 * uy], s=(0.25 * symp * r) ** 2, color=INK, lw=0, zorder=9)
    for s in LABEL[key]:
        i = idx(s, H); ax.annotate(s, (h_[i], L_[i]), xytext=(-58, 16) if s == "L16H21" else (16, 10), textcoords="offset points", fontsize=8, color=MUTED, zorder=6,
                                   arrowprops=dict(arrowstyle="-", color=FAINT, lw=0.6))
    step = 10 if key == "Gemma" else 5
    ax.set_xlim(-1.2, xmax); ax.set_ylim(-1, NL + 0.3); ax.set_yticks(range(0, NL, step)); ax.set_xticks([0, 15, 31])
    ax.tick_params(colors=FAINT, length=0, labelsize=8); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_xlabel("head", color=FAINT, fontsize=8, x=0.3); ax.set_ylabel("layer", color=FAINT, fontsize=8)
    hubs = G["tight"] + G["loose"]; missed = int(sum(lr[i] > F for i in hubs))
    fig.text(left, BOT + HGT + 0.058, key, fontsize=12.5, fontweight="bold", color=INK, va="bottom")
    fig.text(left, BOT + HGT + 0.03, f"{missed} of {len(hubs)} hubs not among the {F} loudest", fontsize=9.5, color=MUTED, va="bottom")
fig.text(0.05, 0.03, "Bonus: in both models the connectome's heads sit lower down than the loudest changes.", fontsize=9, color=MUTED, style="italic")
f = f"{OUT}/hub_vs_loudness_map_v3{'_nostrip' if NOSTRIP else ''}{'_eyes' if EYES else ''}.png"; fig.savefig(f, dpi=170, facecolor=PAPER); plt.close(fig); print(f)
