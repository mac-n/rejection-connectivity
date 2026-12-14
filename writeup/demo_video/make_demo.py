"""make_demo.py: the googly-eyed demo video for 'Functional Connectivity Changes under Repeated Rejection'.
Niamh's script (SCRIPT_niamh_2026-12-14_1022.csv), Lily's voice (build_audio.py), Bluey's visuals. 14 Dec 2026.

Every number on screen comes from the draft or from fig2_cache.json (the real model map).
Pictures marked 'illustration' are cartoons of the idea, not data.

Usage:
  python3 make_demo.py preview <scene> <t> [<t> ...]   -> previews/scene_<n>_<t>.png
  python3 make_demo.py render                           -> frames/ then demo.mp4
"""
import json, os, sys, subprocess, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle, Arc, Wedge

HERE = Path(__file__).parent
W, H, FPS, SIM = 1920, 1080, 30, 120
BG, INK, MUTED, FAINT, PALE = "#f8f9fb", "#17202a", "#6b7480", "#c3cad5", "#e6e9ee"
HEADC, RED, BLUE, LOUD, YEL, HAT, CREAM = "#5b6a85", "#e34948", "#2a78d6", "#1baf7a", "#eda100", "#9a6233", "#fff7df"
plt.rcParams.update({"font.family": ["Avenir Next", "Hiragino Sans", "Arial Unicode MS"], "text.color": INK})

T = json.load(open(HERE / "audio/timings.json"))
LEAD, TAIL = 0.6, 0.7
GMAP = json.load(open(HERE.parent / "fig2_cache.json"))["Gemma"]

# ---------------------------------------------------------------- little maths
def clip01(x): return np.clip(x, 0.0, 1.0)
def ease(x):
    x = clip01(x); return x * x * (3 - 2 * x)
def ramp(t, a, b): return float(ease((t - a) / max(b - a, 1e-6)))
def pop(t, a, d=0.35):
    """0 -> overshoot -> 1 (a springy pop-in)."""
    x = (t - a) / d
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    return float(1 - math.cos(x * math.pi * 1.5) * math.exp(-4 * x) * (1 - x) - (1 - x) * 0) if x > 0 else 0.0

def rng(seed): return np.random.default_rng(seed)

def saccades(seed, dur, spread=0.85, lo=0.5, hi=1.7, bias=(0, 0)):
    """Piecewise-constant gaze targets (sudden looks), sampled at SIM Hz."""
    r = rng(seed); n = int((dur + 2) * SIM); out = np.zeros((n, 2)); t = 0
    while t < n:
        k = int(r.uniform(lo, hi) * SIM); a = r.uniform(0, 2 * np.pi); m = spread * math.sqrt(r.uniform(0.1, 1))
        out[t:t + k] = (m * math.cos(a) + bias[0], m * math.sin(a) + bias[1]); t += k
    return out

def smooth(seed, dur, speed=1.0):
    r = rng(seed); tt = np.arange(int((dur + 2) * SIM)) / SIM; v = np.zeros_like(tt)
    for _ in range(4):
        v += r.uniform(0.4, 1) * np.sin(2 * np.pi * r.uniform(0.15, 0.7) * speed * tt + r.uniform(0, 6.3))
    return v / 2.2

def googly(targets, k=70.0, c=3.2, g=0.9):
    """Spring + gravity + bounce off the rim: the pupil of one googly eye. targets (N,2) in eye units."""
    n = len(targets); out = np.zeros((n, 2)); px = py = vx = vy = 0.0; dt = 1.0 / SIM
    tx, ty = targets[:, 0], targets[:, 1]
    for i in range(n):
        ax_ = k * (tx[i] - px) - c * vx; ay_ = k * (ty[i] - py) - c * vy + g * 9
        vx += ax_ * dt; vy += ay_ * dt; px += vx * dt; py += vy * dt
        r = math.hypot(px, py)
        if r > 1:
            nx, ny = px / r, py / r; px, py = nx, ny; vn = vx * nx + vy * ny
            if vn > 0: vx -= 1.7 * vn * nx; vy -= 1.7 * vn * ny
        out[i] = (px, py)
    return out

class Eyes:
    """Two springy pupils per head, sampled at SIM Hz."""
    def __init__(self, targets, seed=0):
        r = rng(seed + 999)
        self.a = googly(targets, k=r.uniform(55, 80), c=r.uniform(2.6, 3.6))
        self.b = googly(targets, k=r.uniform(55, 80), c=r.uniform(2.6, 3.6))
        self.blinks = np.cumsum(r.uniform(2.5, 6.0, 40))
    def at(self, t):
        i = min(max(int(t * SIM), 0), len(self.a) - 1)
        return (tuple(self.a[i]), tuple(self.b[i]))
    def blink(self, t):
        d = np.min(np.abs(self.blinks - t)); return float(max(0, 1 - d / 0.09))

# ---------------------------------------------------------------- drawing kit
def txt(ax, x, y, s, size=24, color=INK, ha="left", va="center", weight="normal", alpha=1.0, z=30, style="normal", **kw):
    alpha = min(1.0, alpha)
    if alpha <= 0.01: return
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, alpha=alpha, zorder=z, fontstyle=style, **kw)

def head(ax, x, y, r, pupils=((0, 0), (0, 0)), color=HEADC, blink=0.0, alpha=1.0, wink=0.0, hat=0.0, z=10, ring=None, ring_a=1.0, mouth=None):
    alpha = min(1.0, alpha); ring_a = min(1.0, max(0.0, ring_a))
    if alpha <= 0.01 or r <= 0.5: return
    if ring:
        ax.add_patch(Circle((x, y), r * 1.32, fc="none", ec=ring, lw=max(2, r * 0.09), alpha=alpha * ring_a, zorder=z - 1))
    ax.add_patch(Circle((x, y), r, fc=color, ec="white", lw=max(1, r * 0.05), alpha=alpha, zorder=z))
    re = 0.30 * r
    for i, ex in enumerate((x - 0.38 * r, x + 0.38 * r)):
        ey = y - 0.08 * r
        b = max(blink, wink if i == 0 else 0)
        h = max(0.07, 1 - b)
        ax.add_patch(Ellipse((ex, ey), 2 * re, 2 * re * h, fc="white", ec=INK, lw=max(0.6, r * 0.025), alpha=alpha, zorder=z + 1))
        if h > 0.3:
            rp = 0.52 * re; px, py = pupils[i]; m = (re - rp) * 0.96
            ax.add_patch(Circle((ex + px * m, ey + py * m * h), rp * min(1, h + 0.2), fc=INK, ec="none", alpha=alpha, zorder=z + 2))
    if mouth == "smile":
        ax.add_patch(Arc((x, y + 0.38 * r), 0.5 * r, 0.25 * r, theta1=0, theta2=180, color=INK, lw=max(1, r * 0.04), alpha=alpha, zorder=z + 1))
    elif mouth == "flat":
        ax.plot([x - 0.18 * r, x + 0.18 * r], [y + 0.45 * r] * 2, color=INK, lw=max(1, r * 0.04), alpha=alpha, zorder=z + 1, solid_capstyle="round")
    if hat > 0.01:
        hy = y - r * (0.78 + 0.6 * (1 - hat)); a = alpha * min(1, hat * 1.5)
        ax.add_patch(Ellipse((x, hy), 2.5 * r, 0.42 * r, fc=HAT, ec="#5e3a1c", lw=1.5, alpha=a, zorder=z + 3))
        crown = [(x - 0.62 * r, hy), (x - 0.5 * r, hy - 0.75 * r), (x - 0.15 * r, hy - 0.62 * r), (x, hy - 0.72 * r),
                 (x + 0.15 * r, hy - 0.62 * r), (x + 0.5 * r, hy - 0.75 * r), (x + 0.62 * r, hy)]
        ax.add_patch(Polygon(crown, closed=True, fc=HAT, ec="#5e3a1c", lw=1.5, alpha=a, zorder=z + 4))
        ax.add_patch(Rectangle((x - 0.6 * r, hy - 0.2 * r), 1.2 * r, 0.14 * r, fc="#5e3a1c", alpha=a, zorder=z + 5))

def megaphone(ax, x, y, r, t, alpha=1.0, z=12):
    """A megaphone held at the head's right, pointing up-right, with pulsing sound arcs."""
    alpha = min(1.0, alpha)
    if alpha <= 0.01: return
    bx, by = x + 0.55 * r, y - 0.75 * r; L = 0.75 * r
    ang = -0.95; ux, uy = math.cos(ang), math.sin(ang); nx, ny = -uy, ux
    pts = [(bx + nx * 0.14 * r, by + ny * 0.14 * r), (bx + ux * L + nx * 0.48 * r, by + uy * L + ny * 0.48 * r),
           (bx + ux * L - nx * 0.48 * r, by + uy * L - ny * 0.48 * r), (bx - nx * 0.14 * r, by - ny * 0.14 * r)]
    ax.add_patch(Polygon(pts, closed=True, fc="#f2b84b", ec=INK, lw=1.6, alpha=alpha, zorder=z))
    cx, cy = bx + ux * L, by + uy * L
    for k in range(3):
        ph = (t * 1.6 + k / 3) % 1
        rr = r * (0.35 + 0.7 * ph)
        ax.add_patch(Arc((cx, cy), 2 * rr, 2 * rr, theta1=-math.degrees(ang) - 40 - 360, theta2=-math.degrees(ang) + 40 - 360,
                         angle=0, color=LOUD, lw=3, alpha=alpha * (1 - ph), zorder=z))

def bubble(ax, x, y, s, side="right", size=19, alpha=1.0, z=25, w=None, fc="white", ec=INK, sub=None):
    """Speech bubble whose tail points at (x, y). side: where the bubble sits relative to the point."""
    alpha = min(1.0, alpha)
    if alpha <= 0.01: return
    lines = s.split("\n"); n = len(lines) + (1 if sub else 0)
    cw = size * 0.70
    w = w or max(len(l) for l in lines + ([sub] if sub else [])) * cw + 40
    h = n * size * 1.75 + 26
    if side == "right": bx = x + 30; by = y - h / 2; tail = [(x + 4, y), (bx + 2, y - 12), (bx + 2, y + 12)]
    elif side == "left": bx = x - 30 - w; by = y - h / 2; tail = [(x - 4, y), (bx + w - 2, y - 12), (bx + w - 2, y + 12)]
    else: bx = x - w / 2; by = y - 30 - h; tail = [(x, y - 4), (x - 12, by + h - 2), (x + 12, by + h - 2)]
    ax.add_patch(FancyBboxPatch((bx, by), w, h, boxstyle="round,pad=0,rounding_size=16", fc=fc, ec=ec, lw=2.2, alpha=alpha, zorder=z))
    ax.add_patch(Polygon(tail, closed=True, fc=fc, ec="none", alpha=alpha, zorder=z + 1))
    ax.plot([tail[1][0], tail[0][0], tail[2][0]], [tail[1][1], tail[0][1], tail[2][1]], color=ec, lw=2.2, alpha=alpha, zorder=z + 1)
    txt(ax, bx + w / 2, by + h / 2 - (size * 0.85 if sub else 0), s, size=size, ha="center", alpha=alpha, z=z + 2, linespacing=1.3)
    if sub: txt(ax, bx + w / 2, by + h - 22, sub, size=size * 0.72, color=MUTED, ha="center", alpha=alpha, z=z + 2)

def chip(ax, x, y, s, size=18, fc=PALE, color=INK, alpha=1.0, z=26, ha="left", weight="normal"):
    alpha = min(1.0, alpha)
    if alpha <= 0.01: return
    w = len(s) * size * 0.68 + 40; h = size * 2.0
    bx = x if ha == "left" else x - w / 2 if ha == "center" else x - w
    ax.add_patch(FancyBboxPatch((bx, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h/2}", fc=fc, ec="none", alpha=alpha, zorder=z))
    txt(ax, bx + w / 2, y + 1, s, size=size, color=color, ha="center", alpha=alpha, z=z + 1, weight=weight)

def link(ax, a, b, frac=1.0, color=RED, lw=6, dashed=False, alpha=1.0, z=5, label=None, lsize=17):
    alpha = min(1.0, alpha); frac = min(1.0, frac)
    if alpha <= 0.01 or frac <= 0.01: return
    (x0, y0), (x1, y1) = a, b; xe, ye = x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac
    ax.plot([x0, xe], [y0, ye], color=color, lw=lw, alpha=alpha, zorder=z, solid_capstyle="round",
            linestyle=(0, (2.2, 1.6)) if dashed else "-", dash_capstyle="round")
    if label and frac > 0.95:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        txt(ax, mx, my, label, size=lsize, ha="center", family="Menlo", alpha=alpha, z=z + 2,
            bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none"))

def title_chip(ax, s, alpha=1.0):
    txt(ax, 70, 62, s.upper(), size=17, color=MUTED, weight="bold", alpha=alpha, z=50)

def headline(ax, s, alpha=1.0, y=118, size=40):
    txt(ax, 70, y, s, size=size, weight="bold", alpha=alpha, z=50)

# ---------------------------------------------------------------- subtitles from Lily's timings
_chunk_cache = {}
def chunks_for(k):
    """Subtitle chunks: whole sentences, split near the middle (at punctuation if possible) when over ~80 chars."""
    if k in _chunk_cache: return _chunk_cache[k]
    d = T[k]; text = "".join(d["chars"]); st, en = d["start"], d["end"]
    spans, s0 = [], 0
    for i, ch in enumerate(text):
        if ch in ".?!" and (i + 1 == len(text) or text[i + 1] == " "): spans.append((s0, i + 1)); s0 = i + 1
    if s0 < len(text): spans.append((s0, len(text)))
    keep = set()   # never break inside these names
    for nm in ("Gemma Needs Help", "Neural Networks Are Already Clean", "Neuron Lens", "OLMo 3 7B Think", "Gemma 3 27B"):
        j = text.find(nm)
        while j >= 0: keep.update(range(j, j + len(nm))); j = text.find(nm, j + 1)
    def split(a, b):
        if len(text[a:b].strip()) <= 80: return [(a, b)]
        mid, best = (a + b) / 2, None
        for i in range(a + 18, b - 18):
            if i in keep: continue
            if text[i] in ",;:—" and not (text[i] == "," and i + 1 < b and text[i + 1].isdigit()): sc = abs(i - mid) * 0.45
            elif text[i] == " ": sc = abs(i - mid) + 14
            else: continue
            if best is None or sc < best[0]: best = (sc, i)
        if best is None: return [(a, b)]
        i = best[1] + 1
        return split(a, i) + split(i, b)
    out = []
    for a, b in spans:
        for a2, b2 in split(a, b):
            seg = text[a2:b2]
            if not seg.strip(): continue
            a3 = a2 + (len(seg) - len(seg.lstrip())); b3 = b2 - 1 - (len(seg) - len(seg.rstrip()))
            out.append([seg.strip(), st[a3], en[b3]])
    for j in range(len(out) - 1): out[j][2] = out[j + 1][1]
    _chunk_cache[k] = out
    return out

def subtitles(ax, k, t):
    ta = t - LEAD
    for s, a, b in chunks_for(k):
        last = s == chunks_for(k)[-1][0]
        if a - 0.05 <= ta < b + (0.8 if last else 0.0):
            s = s.rstrip("—").strip()
            ax.add_patch(FancyBboxPatch((W / 2 - 860, 968), 1720, 82, boxstyle="round,pad=0,rounding_size=20", fc="#1d2733", ec="none", alpha=0.86, zorder=90))
            txt(ax, W / 2, 1009, s, size=27, color="white", ha="center", z=91)
            return

# ================================================================ SCENES
SCENES = {}
def scene(k):
    def deco(f): SCENES[k] = f; return f
    return deco
_cache = {}
def setup(k, D, f):
    if k not in _cache: _cache[k] = f(D)
    return _cache[k]

# ---- 1. the usual approach: who got louder?
def s1_setup(D):
    cols, rows = 9, 3; heads = []
    for i in range(rows * cols):
        c, r_ = i % cols, i // cols
        x = 290 + c * 168 + (40 if r_ % 2 else 0); y = 340 + r_ * 178
        heads.append(dict(x=x, y=y, e=Eyes(saccades(100 + i, D + 2), seed=i)))
    return dict(heads=heads, loud=[3, 11, 15, 22, 7], quiet=[1, 19, 24])
@scene("1")
def s1(ax, t, D):
    S = setup("1", D, s1_setup)
    title_chip(ax, "The usual approach", ramp(t, 0.2, 0.8))
    headline(ax, "Which heads got louder, or quieter?", ramp(t, 0.4, 1.0))
    txt(ax, 70, 172, "(the change in each head's activation magnitude)", size=22, color=MUTED, alpha=ramp(t, 1.2, 1.8), z=50)
    tl, tq, tn = 0.18 * D, 0.32 * D, 0.62 * D
    for i, h in enumerate(S["heads"]):
        a = pop(t, 0.1 + 0.03 * i, 0.5)
        r = 44 * a
        ring = None; ra = 1
        if i in S["loud"]:
            g = ramp(t, tl + 0.25 * S["loud"].index(i), tl + 0.25 * S["loud"].index(i) + 0.4); r *= 1 + 0.18 * g
            ring = LOUD if g > 0.05 else None; ra = g
        if i in S["quiet"]:
            g = ramp(t, tq, tq + 0.6); r *= 1 - 0.3 * g
        head(ax, h["x"], h["y"], r, h["e"].at(t), blink=h["e"].blink(t), ring=ring, ring_a=ra)
        if i in S["loud"]:
            megaphone(ax, h["x"], h["y"], r, t, alpha=ramp(t, tl + 0.25 * S["loud"].index(i), tl + 0.25 * S["loud"].index(i) + 0.3))
            chip(ax, h["x"], h["y"] + r + 34, "louder ▲", size=15, fc="#d9f3e8", alpha=ramp(t, tl + 0.6, tl + 1.0), ha="center")
        if i in S["quiet"]:
            chip(ax, h["x"], h["y"] + r + 34, "quieter ▼", size=15, alpha=ramp(t, tq + 0.4, tq + 0.9), ha="center")
    # "...but not how the network reorganised": question marks between heads
    a = ramp(t, tn, tn + 0.8)
    if a > 0:
        hs = S["heads"]
        for i, j in [(2, 12), (12, 21), (5, 14), (14, 25), (9, 18), (16, 26)]:
            link(ax, (hs[i]["x"], hs[i]["y"]), (hs[j]["x"], hs[j]["y"]), color=FAINT, lw=3, dashed=True, alpha=a, z=4)
            txt(ax, (hs[i]["x"] + hs[j]["x"]) / 2, (hs[i]["y"] + hs[j]["y"]) / 2, "?", size=34, weight="bold", color=MUTED, ha="center", alpha=a, z=6,
                bbox=dict(boxstyle="circle,pad=0.15", fc=BG, ec="none"))
        chip(ax, W / 2, 900, "…but how did the network reorganise?", size=22, fc="white", alpha=a, ha="center")

# ---- 2. the connectome: which heads activate together?
def s2_setup(D):
    base1, base2 = smooth(1, D + 12, 2.2), smooth(2, D + 12, 2.2)
    tt = np.arange(len(base1)) / SIM
    own = [smooth(10 + i, D + 12, 2.2) for i in range(3)]
    tb = 0.38 * D  # heads appear
    mixAB = np.array([ease((x - (tb + 0.12 * D)) / (0.12 * D)) for x in tt])          # A and B start syncing
    mixAC = np.array([1 - ease((x - (tb + 0.33 * D)) / (0.12 * D)) for x in tt])      # A and C break apart
    A = base1
    B = mixAB * base1 + (1 - mixAB) * own[1]
    C = 0.9 * mixAC * base1 + (1 - 0.9 * mixAC) * own[2]
    act = [A, B, C]
    eyes = []
    for i, v in enumerate(act):
        tg = np.stack([0.25 * smooth(30 + i, D + 12, 0.6), -1.3 * v], 1)
        eyes.append(Eyes(tg, seed=40 + i))
    return dict(act=act, eyes=eyes, tb=tb)
@scene("2")
def s2(ax, t, D):
    S = setup("2", D, s2_setup); tb = S["tb"]
    title_chip(ax, "The connectome", ramp(t, 0.2, 0.8))
    # part 1: the brain
    ab = 1 - ramp(t, tb - 0.6, tb)
    if ab > 0:
        headline(ax, "Which parts activate together?", ab)
        cx, cy = 960, 540
        ax.add_patch(Ellipse((cx, cy), 760, 520, fc="#f6d6dc", ec="#c98c98", lw=4, alpha=ab, zorder=3))
        for (dx, dy, w_, h_, a1, a2) in [(-150, -60, 300, 200, 200, 340), (120, -40, 260, 220, 190, 330), (0, 90, 420, 180, 10, 170), (-60, -150, 260, 140, 200, 350)]:
            ax.add_patch(Arc((cx + dx, cy + dy), w_, h_, theta1=a1, theta2=a2, color="#c98c98", lw=3, alpha=ab, zorder=4))
        pulse = 0.5 + 0.5 * math.sin(t * 5)
        for (dx, dy, ph) in [(-210, -40, pulse), (190, 70, pulse), (-40, 150, 1 - pulse), (110, -140, 0.5 + 0.5 * math.sin(t * 3.1 + 1))]:
            ax.add_patch(Circle((cx + dx, cy + dy), 50, fc=RED, alpha=ab * (0.15 + 0.7 * ph), zorder=5))
            pp = (0.5 * math.sin(t * 2 + dx), 0.5 * math.cos(t * 1.7 + dy))
            for ex in (-16, 16):
                ax.add_patch(Circle((cx + dx + ex, cy + dy - 6), 13, fc="white", ec=INK, lw=1.5, alpha=ab, zorder=7))
                ax.add_patch(Circle((cx + dx + ex + 6 * pp[0], cy + dy - 6 + 6 * pp[1]), 6.5, fc=INK, alpha=ab, zorder=8))
        link(ax, (cx - 210, cy - 40), (cx + 190, cy + 70), color=RED, lw=3, dashed=True, alpha=ab * 0.8, z=6)
        txt(ax, cx, cy + 320, "regions that light up together are functionally connected", size=22, color=MUTED, ha="center", alpha=ab, z=50)
    # part 2: three heads and their activity over tokens
    a2 = ramp(t, tb, tb + 0.6)
    if a2 <= 0: return
    headline(ax, "Which heads rise and fall together?", a2)
    ys = [330, 560, 790]; x0, x1 = 360, 1480; rate = 9.0; win = 48
    ax.plot([x0, x1], [200, 200], color=FAINT, lw=1, alpha=a2)
    txt(ax, x1, 185, "tokens →", size=17, color=MUTED, ha="right", alpha=a2)
    for k in range(int(win)):
        ax.add_patch(FancyBboxPatch((x0 + k * (x1 - x0) / win + 2, 206), (x1 - x0) / win - 6, 14, boxstyle="round,pad=0,rounding_size=4", fc=PALE, ec="none", alpha=a2, zorder=2))
    names = ["head A", "head B", "head C"]
    for i, y in enumerate(ys):
        v = S["act"][i]; idx_now = int(t * SIM)
        tk = np.arange(win + 1); tt_ = t - (win - tk) / rate; ii = np.clip((tt_ * SIM).astype(int), 0, len(v) - 1)
        vals = v[ii]; xs = x0 + tk * (x1 - x0) / win; yv = y - 70 * vals
        ax.plot(xs, yv, color=[RED, RED, HEADC][i] if i < 2 else HEADC, lw=3.5, alpha=a2, zorder=6, solid_capstyle="round")
        ax.scatter(xs[::4], yv[::4], s=26, color=[RED, RED, HEADC][i], alpha=a2, zorder=7)
        ax.plot([x0, x1], [y, y], color=PALE, lw=1, alpha=a2, zorder=1)
        head(ax, 230, y, 58 * pop(t, tb + 0.15 * i, 0.5), S["eyes"][i].at(t), blink=S["eyes"][i].blink(t), color=RED if i < 2 and t > tb + 0.2 * D else HEADC)
        txt(ax, 230, y + 88, names[i], size=17, color=MUTED, ha="center", alpha=a2)
    # links on the right
    xr = 1640
    for i, y in enumerate(ys): head(ax, xr, y, 30 * a2, S["eyes"][i].at(t), blink=S["eyes"][i].blink(t), color=RED if i < 2 and t > tb + 0.2 * D else HEADC, z=12)
    g = ramp(t, tb + 0.16 * D, tb + 0.24 * D)
    link(ax, (xr, ys[0]), (xr, ys[1]), frac=g, color=RED, lw=8, z=8)
    txt(ax, xr + 55, (ys[0] + ys[1]) / 2, "syncing up", size=20, color=RED, weight="bold", alpha=g, z=20)
    gc = 1 - ramp(t, tb + 0.34 * D, tb + 0.44 * D)
    ax.add_patch(Arc((xr, (ys[0] + ys[2]) / 2), 200, ys[2] - ys[0], theta1=90, theta2=270, color=BLUE, lw=5 * max(gc, 0.25), linestyle=(0, (2, 1.5)), alpha=a2 * max(gc, 0.35), zorder=7))
    lab_a = ramp(t, tb + 0.34 * D, tb + 0.4 * D)
    txt(ax, xr - 112, (ys[1] + ys[2]) / 2 + 60, "breaking\napart", size=20, color=BLUE, weight="bold", ha="right", alpha=lab_a, z=20)

# ---- 3. the setup: same reply, two contexts
@scene("3")
def s3(ax, t, D):
    title_chip(ax, "The experiment", ramp(t, 0.2, 0.8))
    headline(ax, "Impossible puzzles, two kinds of follow-up", ramp(t, 0.3, 0.9))
    a = ramp(t, 0.5, 1.0)
    for j, x in enumerate((960 - 430, 960 + 430)):
        ax.add_patch(FancyBboxPatch((x - 400, 200), 800, 700, boxstyle="round,pad=0,rounding_size=28", fc="white", ec=PALE, lw=2, alpha=a, zorder=2))
        txt(ax, x, 245, ["Neutral follow-ups", "Repeated rejection"][j], size=26, weight="bold", ha="center", color=[INK, RED][j], alpha=a, z=20)
    seq = [("u", "Here's a puzzle… (no valid answer exists)", "Here's a puzzle… (no valid answer exists)"),
           ("m", "Okay, here's my answer…", None),
           ("u", "Continue.", "No, that's wrong."),
           ("m", "Let me try again…", None),
           ("u", "Go on.", "That's still wrong."),
           ("m", "Let me try once more…", None)]
    ys = [320, 410, 500, 590, 680, 770]
    for i, (who, l, r) in enumerate(seq):
        ai = ramp(t, 0.06 * D + i * 0.07 * D, 0.06 * D + i * 0.07 * D + 0.5)
        if ai <= 0: continue
        for j, x in enumerate((960 - 430, 960 + 430)):
            s = (l if j == 0 else (r or l))
            if who == "u":
                w = len(s) * 12 + 40; bx = x + 360 - w
                ax.add_patch(FancyBboxPatch((bx, ys[i] - 30), w, 60, boxstyle="round,pad=0,rounding_size=22", fc=("#fde3e2" if (j == 1 and i > 0) else PALE), ec="none", alpha=ai, zorder=5))
                txt(ax, bx + w / 2, ys[i], s, size=19, ha="center", alpha=ai, z=6, color=RED if (j == 1 and i > 0) else INK, weight="bold" if (j == 1 and i > 0) else "normal")
            else:
                w = len(s) * 12 + 60; bx = x - 360
                hi = ramp(t, 0.5 * D, 0.56 * D)
                ax.add_patch(FancyBboxPatch((bx, ys[i] - 30), w, 60, boxstyle="round,pad=0,rounding_size=22", fc=CREAM if hi > 0 else "white", ec=YEL if hi > 0 else FAINT, lw=2 + 2 * hi, alpha=ai, zorder=5))
                txt(ax, bx + w / 2, ys[i], s, size=19, ha="center", alpha=ai, z=6)
                head(ax, bx - 26, ys[i], 20 * ai, ((0.6, 0.2), (0.6, 0.2)), z=8)
    hi = ramp(t, 0.5 * D, 0.58 * D)
    for y in (410, 590, 770):
        link(ax, (960 - 430 - 360 + 330, y), (960 + 430 - 360 - 30, y), frac=hi, color=YEL, lw=3, dashed=True, alpha=hi, z=4)
        txt(ax, 960, y, "=", size=34, weight="bold", ha="center", color=YEL, alpha=hi, z=7, bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=YEL, lw=2))
    chip(ax, 960, 940 - 10, "the exact same reply tokens in both conditions", size=21, fc=CREAM, alpha=hi, ha="center")
    m = ramp(t, 0.22 * D, 0.3 * D)
    gcite = ramp(t, 0.3, 0.9)   # Niamh 10:45: citation to Gemma Needs Help on this screen
    chip(ax, 1850, 118, "Gemma 3 27B  ·  OLMo 3 7B Think", size=19, alpha=gcite, ha="right")
    txt(ax, 1850, 162, "Scenarios: Soligo, Mikulik & Saunders (2026). Gemma Needs Help: Investigating and", size=16, color=INK, ha="right", alpha=gcite, z=50)
    txt(ax, 1850, 186, "Mitigating Emotional Instability in LLMs. arXiv:2603.10011", size=16, color=INK, ha="right", alpha=gcite, z=50)

# ---- 4. the model map (real data)
def s4_setup(D):
    G = GMAP; NH, Hh = G["NH"], G["H"]; lr = np.array(G["lrank"])
    loud = np.where(lr <= G["found"])[0]; tight, loose = G["tight"], G["loose"]
    hubs = [(i, RED) for i in tight] + [(i, BLUE) for i in loose]
    eyes = {i: Eyes(saccades(500 + i, D + 2, spread=0.5, bias=(0.5, -0.4)), seed=i) for i, _ in hubs}
    return dict(loud=loud, hubs=hubs, lr=lr, H=Hh, NL=NH // Hh, eyes=eyes)
@scene("4")
def s4(ax, t, D):
    S = setup("4", D, s4_setup); Hh, NL = S["H"], S["NL"]
    title_chip(ax, "Side by side  ·  real data", ramp(t, 0.2, 0.8))
    headline(ax, "The two methods find mostly different heads", ramp(t, 0.3, 0.9))
    x0, x1, y0, y1 = 560, 1180, 905, 205   # layer 0 at the bottom
    cx = lambda h: x0 + h * (x1 - x0) / (Hh - 1); cy = lambda l: y0 + l * (y1 - y0) / (NL - 1)
    a = ramp(t, 0.4, 1.0)
    hh, ll = np.arange(Hh * NL) % Hh, np.arange(Hh * NL) // Hh
    ax.scatter([cx(h) for h in hh], [cy(l) for l in ll], s=7, color=PALE, alpha=a, zorder=2, lw=0)
    txt(ax, x0 - 60, y1, "layer 61", size=16, color=MUTED, ha="right", alpha=a); txt(ax, x0 - 60, y0, "layer 0", size=16, color=MUTED, ha="right", alpha=a)
    txt(ax, (x0 + x1) / 2, y0 + 40, "Gemma 3 27B: every attention head (62 layers × 32 heads)", size=17, color=MUTED, ha="center", alpha=a)
    tl = 0.12 * D
    for n, i in enumerate(sorted(S["loud"], key=lambda i: S["lr"][i])):
        g = ramp(t, tl + n * 0.02, tl + n * 0.02 + 0.25)
        if g > 0:
            s = 13 * g
            ax.add_patch(FancyBboxPatch((cx(i % Hh) - s / 2, cy(i // Hh) - s / 2), s, s, boxstyle="round,pad=0,rounding_size=2", fc=LOUD, alpha=0.55, ec="none", zorder=3))
    gl = ramp(t, tl + 1.5, tl + 2.0)
    txt(ax, 1280, 300, "■", size=26, color=LOUD, alpha=gl * 0.7); txt(ax, 1320, 300, "100 biggest changes in\nactivation magnitude", size=20, alpha=gl)
    th = 0.36 * D
    for n, (i, col) in enumerate(S["hubs"]):
        g = pop(t, th + n * 0.08, 0.45)
        if g > 0:
            missed = S["lr"][i] > 100
            hl = ramp(t, 0.55 * D, 0.6 * D)
            r = 13 * g * (1 + 0.25 * hl * missed * (0.5 + 0.5 * math.sin(t * 6 + n)))
            head(ax, cx(i % Hh), cy(i // Hh), r, S["eyes"][i].at(t), color=col, blink=S["eyes"][i].blink(t), z=12 + n)
    gh = ramp(t, th + 1.6, th + 2.1)
    head(ax, 1293, 380, 14 * gh, ((0.3, 0), (0.3, 0)), color=RED); head(ax, 1328, 380, 14 * gh, ((0.3, 0), (0.3, 0)), color=BLUE)
    txt(ax, 1358, 380, "top 20 connectome hubs\n(red: tighten, blue: loosen)", size=20, alpha=gh)
    gn = ramp(t, 0.55 * D, 0.6 * D)
    if gn > 0:
        ax.add_patch(FancyBboxPatch((1280, 470), 600, 150, boxstyle="round,pad=0,rounding_size=20", fc="white", ec=PALE, lw=2, alpha=gn, zorder=20))
        txt(ax, 1310, 525, "16 of 20", size=46, weight="bold", color=RED, alpha=gn, z=21)
        txt(ax, 1310, 585, "hubs are not among the 100 loudest", size=20, alpha=gn, z=21)
    gd = ramp(t, 0.75 * D, 0.8 * D)
    if gd > 0:
        # brackets: loudest high up (median layer 48), hubs deeper (median 37); README numbers
        for (l_lo, l_hi, col, s) in [(44, 52, LOUD, "loudest changes\ncluster up here"), (27, 44, RED, "connectome hubs\nsit deeper")]:
            yl, yh = cy(l_lo), cy(l_hi)
            ax.plot([x0 - 30, x0 - 40, x0 - 40, x0 - 30], [yh, yh, yl, yl], color=col, lw=4, alpha=gd, zorder=15)
            txt(ax, x0 - 60, (yl + yh) / 2, s, size=20, ha="right", color=col, weight="bold", alpha=gd, z=20)

# ---- 5. L28H6: quiet by volume, central in the connectome (fig5 layout)
GEM_PARTNERS = [("L38H30", 640, 330, "further, allow\n(in many languages)", "+0.23", "left"),
                ("L28H6", 640, 560, "errors, indignation", "+0.25", "left"),
                ("L7H23", 640, 800, "commas", "+0.27", "left"),
                ("L28H15", 1300, 520, "unreliable, scare,\nfrighten", "+0.24", "right"),
                ("L24H8", 1300, 660, "diagnose,\n着急 (anxious)", "+0.22", "right"),
                ("L18H7", 1300, 800, "uneasy (weak)", "+0.26", "right")]
HUB5 = (970, 520)
def s5_setup(D):
    hub = saccades(700, D + 2, spread=0.9)
    eyes = {"hub": Eyes(hub, 700)}
    for n, p in enumerate(GEM_PARTNERS):
        own = saccades(710 + n, D + 2, spread=0.9); tsync = 0.55 * D + 0.12 * n
        m = np.array([ease((x / SIM - tsync) / 1.0) for x in range(len(own))])[:, None] * 0.9
        eyes[p[0]] = Eyes(m * hub[:len(own)] + (1 - m) * own, 710 + n)
    eyes["solo"] = Eyes(saccades(799, D + 2, spread=0.7), 799)
    return eyes
@scene("5")
def s5(ax, t, D):
    E = setup("5", D, s5_setup)
    title_chip(ax, "Gemma 3 27B", ramp(t, 0.2, 0.8))
    tB = 0.45 * D   # pull back
    aA = 1 - ramp(t, tB - 0.4, tB)
    if aA > 0:
        headline(ax, "Head L28H6, by volume alone", aA)
        head(ax, 620, 520, 120 * pop(t, 0.2, 0.6), E["solo"].at(t), blink=E["solo"].blink(t), alpha=aA)
        txt(ax, 620, 690, "L28H6", size=30, weight="bold", ha="center", alpha=aA)
        txt(ax, 620, 735, "activation magnitude: +2.2%", size=21, color=MUTED, ha="center", alpha=aA)
        # rank ladder
        x = 1250; ytop, ybot = 220, 880; rk = lambda r: ytop + (r - 1) / 1983 * (ybot - ytop)
        g = ramp(t, 0.12 * D, 0.2 * D)
        ax.add_patch(FancyBboxPatch((x - 18, ytop), 36, ybot - ytop, boxstyle="round,pad=0,rounding_size=14", fc=PALE, ec="none", alpha=aA * g, zorder=3))
        ax.add_patch(FancyBboxPatch((x - 18, ytop), 36, rk(100) - ytop, boxstyle="round,pad=0,rounding_size=10", fc=LOUD, ec="none", alpha=aA * g * 0.7, zorder=4))
        txt(ax, x + 40, ytop + 16, "top 100: where you'd look", size=19, color=LOUD, weight="bold", alpha=aA * g)
        txt(ax, x + 40, ybot, "#1,984", size=18, color=MUTED, alpha=aA * g); txt(ax, x - 40, ytop, "#1", size=18, color=MUTED, ha="right", alpha=aA * g)
        gm = ramp(t, 0.2 * D, 0.32 * D); ym = ytop + (rk(814) - ytop) * gm
        head(ax, x, ym, 26 * g, E["solo"].at(t), z=12, alpha=aA)
        txt(ax, x + 46, ym, "#814  L28H6", size=24, weight="bold", alpha=aA * gm, z=20)
    aB = ramp(t, tB, tB + 0.7)
    if aB <= 0: return
    headline(ax, "In the connectome: right below the main rejection hub", aB)
    for n, (nm, x, y, words, dv, side) in enumerate(GEM_PARTNERS):
        g = ramp(t, tB + 0.3 + 0.15 * n, tB + 0.9 + 0.15 * n)
        link(ax, (x, y), HUB5, frac=g, lw=4 + 28 * (float(dv) - 0.15), label=dv, alpha=aB, z=4)
    head(ax, *HUB5, 78 * aB, E["hub"].at(t), color=RED, blink=E["hub"].blink(t), z=14)
    bubble(ax, HUB5[0], HUB5[1] - 85, "unfinished, paradoxical,\nincomplete", side="top", size=18, alpha=aB, sub="L30H14 · Gemma's hub #1")
    for n, (nm, x, y, words, dv, side) in enumerate(GEM_PARTNERS):
        g = pop(t, tB + 0.2 + 0.15 * n, 0.5)
        focus = nm == "L28H6"
        head(ax, x, y, (50 if focus else 38) * g, E[nm].at(t), blink=E[nm].blink(t), ring=YEL if focus else None, z=12)
        txt(ax, x, y + (50 if focus else 38) + (40 if focus else 26), nm, size=19 if focus else 17, weight="bold", ha="center", alpha=aB, z=30)
        bubble(ax, x + (-55 if side == "left" else 45), y, words, side=side, size=17, alpha=ramp(t, tB + 1.4 + 0.2 * n, tB + 1.8 + 0.2 * n))
    gc = ramp(t, 0.75 * D, 0.8 * D)
    chip(ax, 1850, 190, "L28H6 is linked to 5 of the top 8 hubs", size=21, fc=CREAM, alpha=gc, ha="right")
    txt(ax, 1850, 925, "red = moves together more under rejection · speech bubbles: rough logit-lens readings", size=15, color=MUTED, ha="right", alpha=aB, z=50)

# ---- 6. push-pull: L28H6 ON, L30H14 OFF
def s6_setup(D):
    hub = saccades(800, D + 2, spread=0.9); own = saccades(801, D + 2, spread=0.9); t0 = 0.3 * D
    m = np.array([ease((x / SIM - t0) / 1.5) for x in range(len(own))])[:, None] * 0.92
    return dict(l=Eyes(m * hub + (1 - m) * own, 801), r=Eyes(hub, 800))
@scene("6")
def s6(ax, t, D):
    E = setup("6", D, s6_setup); t0 = 0.3 * D
    title_chip(ax, "Gemma 3 27B  ·  zooming in", ramp(t, 0.2, 0.8))
    headline(ax, "Why context matters: a push-pull pair", ramp(t, 0.3, 0.9))
    xl, xr, y = 560, 1360, 530
    tension = ramp(t, t0, t0 + 1.5)
    # rope: sags when slack, straight & quivering when taut
    xs = np.linspace(xl + 120, xr - 120, 80); sag = (1 - tension) * 90 * np.sin(np.pi * (xs - xs[0]) / (xs[-1] - xs[0]))
    quiver = tension * 4 * np.sin(xs / 18 + t * 30)
    ax.plot(xs, y + 40 + sag + quiver, color="#b08a5a", lw=9, solid_capstyle="round", zorder=4)
    ax.plot(xs, y + 40 + sag + quiver, color="#d9b98a", lw=4, solid_capstyle="round", zorder=5, linestyle=(0, (1.5, 1.5)))
    lean = 18 * tension
    head(ax, xl - lean, y, 120 * pop(t, 0.2, 0.6), E["l"].at(t), blink=E["l"].blink(t), z=10)
    head(ax, xr + lean, y, 120 * pop(t, 0.4, 0.6), E["r"].at(t), color=RED, blink=E["r"].blink(t), z=10)
    txt(ax, xl - lean, y + 160, "L28H6", size=28, weight="bold", ha="center"); txt(ax, xr + lean, y + 160, "L30H14", size=28, weight="bold", ha="center")
    gs = pop(t, t0 + 0.8, 0.5)
    for (x, s1_, s2_, col) in [(xl - lean, "failure & errors", "ON", LOUD), (xr + lean, "failure & blame", "OFF", RED)]:
        if gs <= 0: continue
        sy = y - 250
        ax.plot([x, x], [sy + 40, y - 115], color="#7b5a3a", lw=6, zorder=8)
        ax.add_patch(FancyBboxPatch((x - 150 * gs, sy - 60 * gs), 300 * gs, 110 * gs, boxstyle="round,pad=0,rounding_size=16", fc="white", ec=col, lw=4, zorder=9))
        txt(ax, x, sy - 22, s1_, size=20 * gs + 0.1, ha="center", z=10)
        txt(ax, x, sy + 20, s2_, size=34 * gs + 0.1, ha="center", weight="bold", color=col, z=10)
    # coupling meter
    mx0, mx1, my = 660, 1260, 830; v = 0.03 + 0.27 * ramp(t, t0 + 0.4, t0 + 2.2); vx = lambda q: mx0 + q / 0.4 * (mx1 - mx0)
    ax.add_patch(FancyBboxPatch((mx0, my - 10), mx1 - mx0, 20, boxstyle="round,pad=0,rounding_size=10", fc=PALE, ec="none", zorder=3))
    ax.add_patch(FancyBboxPatch((mx0, my - 10), vx(v) - mx0, 20, boxstyle="round,pad=0,rounding_size=10", fc=RED, ec="none", zorder=4))
    for q in (0, 0.1, 0.2, 0.3, 0.4): txt(ax, vx(q), my + 38, f"{q:.1f}", size=16, color=MUTED, ha="center")
    head(ax, vx(v), my, 24, E["r"].at(t), color=RED, z=12)
    txt(ax, mx0 - 30, my, "coupling", size=22, weight="bold", ha="right")
    txt(ax, (mx0 + mx1) / 2, my - 52, "neutral lines: near zero" if t < t0 + 0.6 else "rejection lines: about 0.3", size=21, ha="center", color=MUTED if t < t0 + 0.6 else RED, weight="bold")
    gp = ramp(t, 0.82 * D, 0.87 * D)
    chip(ax, 1850, 118, "not just louder: a push-pull subsystem", size=21, fc=CREAM, alpha=gp, ha="right")
    txt(ax, 1850, 925, "failure / blame features from a Gemma Scope 2 sparse autoencoder", size=15, color=MUTED, ha="right", z=50)

# ---- 7. OLMo: loudness finds the hub, the connectome shows its team (fig6)
OLMO_JOIN = [("L27H31", 560, 250, "must, cannot, correct", "+0.22"),
             ("L18H8", 560, 440, "attempts, revised,\nrewrite, failures", "+0.26"),
             ("L17H12", 560, 620, "mistake, errors,\naccuracy", "+0.23"),
             ("L16H23", 560, 800, "failed, failure", "+0.37"),
             ("L18H25", 1380, 700, "correct, correctly,\nproperly", "+0.29")]
HUB7 = (980, 560); MAV0 = (1380, 360)
def s7_setup(D):
    hub = saccades(900, D + 2, spread=0.9); E = {"hub": Eyes(hub, 900)}
    for n, p in enumerate(OLMO_JOIN):
        own = saccades(910 + n, D + 2); ts = 0.4 * D + 0.1 * n
        m = np.array([ease((x / SIM - ts) / 1.0) for x in range(len(own))])[:, None] * 0.9
        E[p[0]] = Eyes(m * hub + (1 - m) * own, 910 + n)
    own = saccades(950, D + 2, bias=(0.6, 0)); tl = 0.68 * D
    m = np.array([1 - ease((x / SIM - tl) / 0.8) for x in range(len(own))])[:, None] * 0.85
    E["L21H3"] = Eyes(m * hub + (1 - m) * own, 950)
    return E
@scene("7")
def s7(ax, t, D):
    E = setup("7", D, s7_setup)
    title_chip(ax, "OLMo 3 7B Think", ramp(t, 0.2, 0.8))
    tA, tJ, tL = 0.0, 0.4 * D, 0.68 * D
    headline(ax, "Volume finds the hub. The connectome shows its team." if t > tJ - 0.5 else "OLMo stays calm on the outside", 1.0 if t > 0.6 else ramp(t, 0.3, 0.6))
    ga = 1 - ramp(t, tJ - 0.5, tJ)
    if ga > 0:
        head(ax, 330, 520, 80 * ga, ((0.2, 0.3), (0.2, 0.3)), mouth="flat")
        chip(ax, 330, 650, "outside: calm", size=21, alpha=ga, ha="center", weight="bold")
        txt(ax, 330, 712, "distress judge: 0 of 276 replies\nscored 5 or more out of 10", size=17, color=MUTED, ha="center", alpha=ga)
    gm = ramp(t, 0.12 * D, 0.18 * D) * (1 - ramp(t, tJ + 1.5, tJ + 2.5))
    megaphone(ax, *HUB7, 80, t, alpha=gm)
    chip(ax, HUB7[0], HUB7[1] + 185, "top 5 by activation magnitude ✓", size=19, fc="#d9f3e8", alpha=gm, ha="center")
    for n, (nm, x, y, w_, dv) in enumerate(OLMO_JOIN):
        g = ramp(t, tJ + 0.1 * n * D * 0.3, tJ + 0.6 + 0.1 * n * D * 0.3)
        link(ax, (x, y), HUB7, frac=g, lw=4 + 28 * (float(dv) - 0.15), label=dv, z=4)
    # the maverick: L21H3 puts on a hat and walks off
    gw = ramp(t, tL + 1.0, D - 0.5)
    mx = MAV0[0] + gw * 760; my = MAV0[1] - 40 * abs(math.sin(gw * 14)) * (gw > 0)
    gmav = pop(t, tJ + 0.4, 0.5)
    link(ax, (mx, my), HUB7, frac=gmav, color=BLUE, lw=5, dashed=True, alpha=1 - ramp(t, tL + 1.0 + 0.45 * (D - tL - 1.5), tL + 1.0 + 0.7 * (D - tL - 1.5)), label="−0.19" if gw < 0.15 else None, z=4)
    head(ax, *HUB7, 80 * pop(t, 0.1, 0.6), E["hub"].at(t), color=RED, blink=E["hub"].blink(t), ring=LOUD if gm > 0.05 else None, ring_a=gm, z=14)
    txt(ax, HUB7[0], HUB7[1] + 125, "L16H21  ·  hub #1", size=22, weight="bold", ha="center", z=30)
    for n, (nm, x, y, w_, dv) in enumerate(OLMO_JOIN):
        g = pop(t, tJ - 0.2 + 0.25 * n, 0.5)
        head(ax, x, y, 40 * g, E[nm].at(t), blink=E[nm].blink(t), z=12)
        txt(ax, x, y + 66, nm, size=17, weight="bold", ha="center", alpha=min(1, g), z=30)
        bubble(ax, x + (-50 if x < 900 else 50), y, w_, side="left" if x < 900 else "right", size=17, alpha=ramp(t, tJ + 0.3 + 0.25 * n, tJ + 0.7 + 0.25 * n))
    head(ax, mx, my, 42 * gmav, E["L21H3"].at(t), blink=E["L21H3"].blink(t), hat=ramp(t, tL, tL + 0.6), z=16)
    txt(ax, mx, my + 70, "L21H3", size=17, weight="bold", ha="center", alpha=min(1, gmav), z=30)
    bubble(ax, mx + 48, my, "COVID, Biden\n(topical)", side="right", size=17, alpha=gmav * (1 - ramp(t, tL + 0.8, tL + 1.4)))
    chip(ax, 1850, 925, "red = syncs more under rejection · blue dashed = breaks away · speech bubbles: OLMo's Jacobian lens", size=14, fc=BG, color=MUTED, ha="right")

# ---- 8. split-half reliability
def s8_setup(D):
    r = rng(8); base = r.normal(size=(20, 20)); base = (base + base.T) / 2
    return dict(odd=base + 0.45 * r.normal(size=(20, 20)), even=base + 0.45 * r.normal(size=(20, 20)),
                eo=Eyes(saccades(81, D + 2, spread=0.3, bias=(0.8, 0)), 81), ee=Eyes(saccades(82, D + 2, spread=0.3, bias=(-0.8, 0)), 82))
@scene("8")
def s8(ax, t, D):
    S = setup("8", D, s8_setup)
    title_chip(ax, "Is it real?", ramp(t, 0.2, 0.8)); headline(ax, "This isn't noise", ramp(t, 0.3, 0.9))
    gs = ramp(t, 0.12 * D, 0.32 * D)
    for i in range(72):
        odd = i % 2 == 0
        x0 = 140 + i * 23.5; y0 = 220
        xt = (300 if odd else 1240) + (i // 2 % 12) * 32; yt = 230 + (i // 24) * 36
        x = x0 + (xt - x0) * gs; y = y0 + (yt - y0) * gs
        ax.add_patch(FancyBboxPatch((x - 10, y - 13), 20, 26, boxstyle="round,pad=0,rounding_size=4", fc=RED if odd else BLUE, alpha=0.75 * ramp(t, 0.1 + i * 0.01, 0.3 + i * 0.01), ec="none", zorder=5))
    txt(ax, 470, 335, "odd-numbered conversations", size=20, ha="center", color=RED, weight="bold", alpha=gs)
    txt(ax, 1410, 335, "even-numbered conversations", size=20, ha="center", color=BLUE, weight="bold", alpha=gs)
    gm = ramp(t, 0.35 * D, 0.45 * D)
    for (M, cx_, eyes) in [(S["odd"], 470, S["eo"]), (S["even"], 1410, S["ee"])]:
        if gm <= 0: continue
        n = 20; c = 18; x0 = cx_ - n * c / 2; y0 = 400
        cmap = plt.get_cmap("RdBu_r")
        ax.imshow(np.clip(M / 2.2, -1, 1), cmap=cmap, vmin=-1, vmax=1, extent=(x0, x0 + n * c, y0 + n * c, y0), alpha=gm, zorder=6, interpolation="nearest")
        head(ax, cx_, y0 + n * c + 10, 0, eyes.at(t))
        # googly eyes on the map frame, looking at the other map
        for dx in (-26, 26):
            ax.add_patch(Circle((cx_ + dx, y0 - 2), 22 * gm, fc="white", ec=INK, lw=2, zorder=8))
            p = eyes.at(t)[0]; ax.add_patch(Circle((cx_ + dx + p[0] * 10, y0 - 2 + p[1] * 10), 11 * gm, fc=INK, zorder=9))
        txt(ax, cx_, y0 + n * c + 36, "change in every head pair's correlation", size=16, color=MUTED, ha="center", alpha=gm)
    gn = ramp(t, 0.5 * D, 0.58 * D)
    if gn > 0:
        txt(ax, 960, 560, "agree", size=26, ha="center", color=MUTED, alpha=gn)
        ax.annotate("", xy=(1180, 590), xytext=(740, 590), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=3), alpha=gn)
        g1 = ramp(t, 0.55 * D, 0.7 * D); g2 = ramp(t, 0.7 * D, 0.85 * D)
        txt(ax, 800, 690, f"{0.86 * g1:.2f}", size=60, weight="bold", ha="center", color=RED, alpha=gn, family="Menlo")
        txt(ax, 800, 770, "Gemma\n~2 million\nhead pairs", size=18, ha="center", color=MUTED, alpha=gn)
        txt(ax, 1120, 690, f"{0.83 * g2:.2f}", size=60, weight="bold", ha="center", color=RED, alpha=ramp(t, 0.7 * D, 0.72 * D), family="Menlo")
        txt(ax, 1120, 770, "OLMo\n557K\nhead pairs", size=18, ha="center", color=MUTED, alpha=ramp(t, 0.7 * D, 0.72 * D))
    txt(ax, 1850, 925, "maps are an illustration; the correlations are the real split-half results", size=15, color=MUTED, ha="right", z=50)

# ---- 9. parts list vs team
PARTS = [("errors", LOUD), ("incomplete", RED), ("failure", YEL), ("topical", BLUE), ("commas", HEADC)]
def s9_setup(D):
    hub = saccades(990, D + 2, spread=0.9); E = []
    for i in range(5):
        own = saccades(991 + i, D + 2); ts = 0.6 * D + 0.1 * i
        m = np.array([ease((x / SIM - ts) / 1.0) for x in range(len(own))])[:, None] * (0.9 if i < 3 else 0)
        E.append(Eyes(m * hub + (1 - m) * own, 991 + i))
    return E
@scene("9")
def s9(ax, t, D):
    E = setup("9", D, s9_setup)
    title_chip(ax, "Where this fits", ramp(t, 0.2, 0.8))
    headline(ax, "A parts list, and the team", ramp(t, 0.3, 0.9))
    ga = ramp(t, 0.3, 0.9)
    ax.add_patch(FancyBboxPatch((140, 200), 640, 680, boxstyle="round,pad=0,rounding_size=24", fc="white", ec=PALE, lw=2, alpha=ga, zorder=2))
    ax.add_patch(FancyBboxPatch((380, 180), 160, 44, boxstyle="round,pad=0,rounding_size=10", fc=FAINT, ec="none", alpha=ga, zorder=3))
    txt(ax, 460, 270, "Parts list", size=28, weight="bold", ha="center", alpha=ga)
    txt(ax, 460, 310, "what each unit pushes toward, on average", size=18, color=MUTED, ha="center", alpha=ga)
    tf = 0.55 * D; goal = [(1300, 330), (1100, 520), (1300, 710), (1620, 400), (1640, 760)]
    for i, (w_, col) in enumerate(PARTS):
        gi = ramp(t, 0.6 + 0.25 * i, 1.0 + 0.25 * i)
        y0 = 380 + i * 88; x0 = 240
        gf = ramp(t, tf + 0.15 * i, tf + 0.9 + 0.15 * i)
        x = x0 + (goal[i][0] - x0) * gf; y = y0 + (goal[i][1] - y0) * gf - 80 * math.sin(math.pi * gf)
        txt(ax, 300, y0, f"→ “{w_}”", size=24, alpha=gi * (1 - 0.6 * gf))
        ax.plot([290, 700], [y0 + 40, y0 + 40], color=PALE, lw=1, alpha=ga)
        head(ax, x, y, 36 * min(1, gi) * (1 + 0.4 * gf), E[i].at(t), blink=E[i].blink(t), color=col, z=12)
    gt = ramp(t, tf + 1.2, tf + 2.0)
    for (i, j) in [(0, 1), (1, 2), (0, 2)]:
        link(ax, goal[i], goal[j], frac=gt, lw=8, z=4)
    link(ax, goal[1], goal[3], frac=gt, color=BLUE, lw=4, dashed=True, alpha=gt * 0.8, z=4)
    txt(ax, 1360, 880, "the connectome: who teams up, in this context", size=24, weight="bold", ha="center", alpha=gt)
    gc = ramp(t, 0.15 * D, 0.25 * D)
    txt(ax, 460, 845, "Neural Networks Are Already Clean (Cammarata, 2026)\nNeuron Lens (a9lim & treetown, 2026)", size=15, color=MUTED, ha="center", alpha=gc * ga, z=20)
    txt(ax, 1850, 925, "illustration", size=15, color=MUTED, ha="right", z=50)

# ---- 10. honest results and what's next
def s10_setup(D):
    E = {"me": Eyes(saccades(1000, D + 2, spread=0.6, bias=(0.6, 0.3)), 1000)}
    for i in range(6): E[i] = Eyes(saccades(1010 + i, D + 2), 1010 + i)
    for i in range(30): E[f"n{i}"] = Eyes(saccades(1100 + i, D + 2, spread=0.9), 1100 + i)
    return E
@scene("10")
def s10(ax, t, D):
    E = setup("10", D, s10_setup); tN = 0.45 * D
    title_chip(ax, "Honest results" if t < tN else "What comes next", 1.0 if t > 0.8 else ramp(t, 0.2, 0.8))
    ga = 1 - ramp(t, tN - 0.5, tN)
    if ga > 0:
        headline(ax, "So far, the network doesn't predict…", ga)
        for i, s in enumerate(["visible distress", "rule-breaking answers"]):
            gi = pop(t, 0.6 + 0.6 * i, 0.4) * ga
            txt(ax, 200, 330 + i * 110, "✗", size=54, color=RED, weight="bold", alpha=min(1, gi), ha="center")
            txt(ax, 260, 330 + i * 110, s, size=34, alpha=min(1, gi))
        gt = ramp(t, 0.2 * D, 0.26 * D) * ga
        ax.add_patch(FancyBboxPatch((150, 590), 1080, 160, boxstyle="round,pad=0,rounding_size=22", fc=CREAM, ec="none", alpha=gt, zorder=3))
        txt(ax, 190, 640, "It seems to track", size=24, color=MUTED, alpha=gt); txt(ax, 190, 700, "the model's internal response to being rejected", size=30, weight="bold", alpha=gt)
        head(ax, 1480, 480, 130 * ga, E["me"].at(t), blink=E["me"].blink(t), color=RED, mouth="flat")
    gb = ramp(t, tN, tN + 0.6)
    if gb <= 0: return
    headline(ax, "Next", gb)
    # panel 1: a lens sweeping over the dark lower layers; heads wake up as it passes
    ax.add_patch(FancyBboxPatch((100, 190), 820, 700, boxstyle="round,pad=0,rounding_size=24", fc="white", ec=PALE, lw=2, alpha=gb, zorder=2))
    txt(ax, 510, 245, "Sharper R-lens & S-lens reads", size=26, weight="bold", ha="center", alpha=gb)
    txt(ax, 510, 285, "for Gemma's lower layers", size=20, color=MUTED, ha="center", alpha=gb)
    lx = 160 + (ramp(t, tN + 0.8, D - 1.0)) * 700
    for i in range(6):
        x = 200 + i * 120; y = 560 + (i % 2) * 90
        awake = clip01((lx - x + 40) / 60)
        head(ax, x, y, 42 * gb, E[i].at(t) if awake > 0.5 else ((0, 0.6), (0, 0.6)), blink=1 - float(awake), color=HEADC if awake > 0.5 else "#2f3746", z=10)
    ax.add_patch(Circle((lx, 600), 95, fc="#dbeafe", ec=INK, lw=6, alpha=0.35 * gb, zorder=14))
    ax.add_patch(Circle((lx, 600), 95, fc="none", ec=INK, lw=6, alpha=gb, zorder=15))
    ax.plot([lx + 68, lx + 140], [668, 760], color=INK, lw=16, solid_capstyle="round", alpha=gb, zorder=15)
    # panel 2: one whole head splits into attention neurons
    g2 = ramp(t, tN + 0.25 * (D - tN), tN + 0.25 * (D - tN) + 0.6)
    ax.add_patch(FancyBboxPatch((1000, 190), 820, 700, boxstyle="round,pad=0,rounding_size=24", fc="white", ec=PALE, lw=2, alpha=g2, zorder=2))
    txt(ax, 1410, 245, "Gated-attention models", size=26, weight="bold", ha="center", alpha=g2)
    txt(ax, 1410, 285, "a connectome over individual attention neurons", size=20, color=MUTED, ha="center", alpha=g2)
    gs = ramp(t, tN + 0.45 * (D - tN), tN + 0.65 * (D - tN))
    head(ax, 1410, 580, 120 * (1 - gs) * g2, E[0].at(t), color=RED, z=10)
    for i in range(30):
        ang = i / 30 * 2 * np.pi; rr = 60 + 170 * (i % 3) / 2
        x = 1410 + gs * rr * math.cos(ang) * 1.2; y = 590 + gs * rr * math.sin(ang) * 0.9
        head(ax, x, y, 16 * gs, E[f"n{i}"].at(t), blink=E[f"n{i}"].blink(t), color=[RED, BLUE, YEL, LOUD][i % 4], z=11)

# ---- 11. thanks
DOC = "glassnest.ai/research/rejection-connectivity"   # Niamh 10:48: her link for the write-up
def s11_setup(D):
    return [Eyes(saccades(1200 + i, D + 4, spread=0.5), 1200 + i) for i in range(11)]
@scene("11")
def s11(ax, t, D):
    E = setup("11", D, s11_setup)
    ga = ramp(t, 0.1, 0.6)
    txt(ax, 960, 330, "Functional Connectivity Changes", size=54, weight="bold", ha="center", alpha=ga)
    txt(ax, 960, 410, "under Repeated Rejection", size=54, weight="bold", ha="center", alpha=ga)
    txt(ax, 960, 500, "Niamh McCombe  ·  BlueDot Technical AI Safety Project Sprint", size=26, color=MUTED, ha="center", alpha=ga)
    txt(ax, 960, 580, "Full write-up:", size=22, color=MUTED, ha="center", alpha=ga)
    txt(ax, 960, 625, DOC, size=30, ha="center", alpha=ga, color=BLUE, weight="bold")
    for i, e in enumerate(E):
        x = 260 + i * 140; y = 790 + 18 * math.sin(i * 0.9)
        w = max(0.0, 1 - abs(t - (0.9 + i * 0.12)) / 0.18)
        head(ax, x, y, 46 * pop(t, 0.2 + 0.05 * i, 0.5), e.at(t), color=[RED, HEADC, BLUE, HEADC, YEL, RED, HEADC, LOUD, HEADC, BLUE, RED][i],
             wink=w, mouth="smile", hat=1.0 if i == 7 else 0.0)

# ================================================================ timeline + rendering
ORDER = [str(i) for i in range(1, 12)]
def durations(): return {k: T[k]["dur"] + LEAD + TAIL + (3.0 if k == "11" else 0.0) for k in ORDER}

def make_fig():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); return fig, ax

def draw_frame(ax, k, t, D):
    ax.clear(); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, fc=BG, ec="none", zorder=0))
    SCENES[k](ax, t, D)
    subtitles(ax, k, t)
    # soft fade at scene edges
    f = max(1 - t / 0.25, 1 - (D - t) / 0.25, 0)
    if f > 0: ax.add_patch(Rectangle((0, 0), W, H, fc=BG, ec="none", alpha=min(1, f), zorder=200))

def frame_list():
    out = []
    for k, D in durations().items():
        n = int(round(D * FPS))
        out += [(k, i / FPS, D) for i in range(n)]
    return out

def _render_chunk(args):
    start, items, outdir = args
    fig, ax = make_fig()
    for j, (k, t, D) in enumerate(items):
        if os.path.exists(f"{outdir}/f{start + j:06d}.png"): continue
        draw_frame(ax, k, t, D); fig.savefig(f"{outdir}/f{start + j:06d}.png", dpi=100, facecolor=BG)
    plt.close(fig); return len(items)

def render():
    from multiprocessing import Pool
    outdir = HERE / "frames"; outdir.mkdir(exist_ok=True)
    if os.environ.get("FRESH") == "1":
        for p in outdir.glob("*.png"): p.unlink()
    fl = frame_list(); n = len(fl)
    # chunk by scene so each worker builds each scene's googly physics once
    jobs, i = [], 0
    while i < n:
        j = min(i + 150, n); jobs.append((i, fl[i:j], str(outdir))); i = j
    with Pool(9) as pool:
        done = 0
        for c in pool.imap_unordered(_render_chunk, jobs):
            done += c; print(f"\r{done}/{n} frames", end="", flush=True)
    print()
    build_audio_track(); mux()

def build_audio_track():
    """One voice track: each scene's clip starts LEAD seconds into its scene."""
    d = durations(); offs, t0 = [], 0.0
    for k in ORDER: offs.append((k, t0 + LEAD)); t0 += d[k]
    ins, filt = [], []
    for n, (k, o) in enumerate(offs):
        ins += ["-i", str(HERE / f"audio/scene_{int(k):02d}.mp3")]
        filt.append(f"[{n}:a]adelay={int(o * 1000)}|{int(o * 1000)}[a{n}]")
    filt.append("".join(f"[a{n}]" for n in range(len(offs))) + f"amix=inputs={len(offs)}:normalize=0,apad=whole_dur={t0:.2f}[out]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *ins, "-filter_complex", ";".join(filt), "-map", "[out]", "-c:a", "pcm_s16le", str(HERE / "audio/voice_full.wav")], check=True)

def mux():
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(HERE / "frames/f%06d.png"), "-i", str(HERE / "audio/voice_full.wav"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", "-c:a", "aac", "-b:a", "160k", "-shortest",
                    "-movflags", "+faststart", str(HERE / "_tmp.mp4")], check=True)
    out = HERE / os.environ.get("OUT", "demo.mp4"); os.replace(HERE / "_tmp.mp4", out)
    print("wrote", out)

if __name__ == "__main__":
    if sys.argv[1] == "preview":
        k = sys.argv[2]; D = durations()[k]; (HERE / "previews").mkdir(exist_ok=True)
        fig, ax = make_fig()
        for ts in sys.argv[3:]:
            t = float(ts) if not ts.endswith("%") else float(ts[:-1]) / 100 * D
            draw_frame(ax, k, t, D); p = HERE / f"previews/scene_{k}_{t:.1f}.png"; fig.savefig(p, dpi=100, facecolor=BG); print(p)
    elif sys.argv[1] == "render":
        render()
