"""make_hub_spokes.py: Niamh's design (3 Dec 17:02): "show the hubs actually AS hubs ... spokes ... what it writes is in a speech bubble coming out of the head and what it reads
is like what the little eyes are looking at like that diagram of the muttley head but it's looking at a little rectangle ... we do a sample. not all of them". Bluey drew it.
17:11, her addition: arrange the heads in order of layer ("then we might get a quick and dirty causal view too"): height = layer, and an arrow on each spoke points from the
lower head to the higher one, the only direction influence can run in a transformer reading fixed text. Same-layer pairs get no arrow (neither can influence the other).
Data: Gemma: experiments/gemma/partners_of.py (links; writes = reply 3 through the plain vocabulary, ROUGH), attention kinds from gm__gemma__t{1,2}_{rej,rejswap}.npz.
OLMo: experiments/gemma/olmo_l16h21_neighbours.py (links; writes through OLMo's Jacobian lens, reliable from layer 12 up).
Partners: a sample chosen for legibility from each hub's strongest changed links (said in each caption).
  python make_hub_spokes.py   -> figure_folder/hub_spokes_<model>_<head>.{html,png}"""
import os, subprocess, html, json
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/figure_folder"
# 4 Dec 14:37, Niamh: "opetion 2. and yeah maybe just faint grey lines or something so as not to add clutter". The drawn partners are only the readable ones, which
# made OLMo's hub look like it sits below its partners (18 of its 30 strongest sit BELOW it). Specs with faint=<key> also draw the rest of the hub's 30 strongest
# partners (writeup/hub_top30.json, from hub_top30.py) as faint grey lines and dots in their true layer rows, with no words. SUF=_draft ONLY=L30H14,L16H21 for drafts.
TOP30 = json.load(open(f"{HERE}/hub_top30.json")); FAINT, FAINTTXT = "#bcc5d0", "#98a3b0"
SUF = os.environ.get("SUF", ""); ONLY = [x for x in os.environ.get("ONLY", "").split(",") if x]
RED, BLUE, PART = "#e34948", "#2a78d6", "#5b6b86"; HUBFILL = {"tight": RED, "loose": BLUE}
INK, MUTED, PAPER, CARD, LINE = "#17202a", "#55606c", "#fbfcfd", "#eef2f6", "#d3dbe4"
ROUGH = "rough readings until Gemma's lens is fitted"

SPECS = [
    dict(model="gemma", name="L30H14", layer=30, nlayers=62, role="tight", title="L30H14, the centre of Gemma's tightening network", faint="gemma_L30H14",
         caption_faint="Gemma 3 27B. L30H14 and six of its 30 strongest partners, drawn in full: ones whose words can be read. Faint grey lines: the other 24. Of all 30, 19 sit below it, 10 above. All six drawn in full move together more with it under rejection. Speech bubbles: what each head writes more of under rejection (" + ROUGH + "). Grey tags: where each head looks.",
         rank="#1 of 2,046 heads for the rejection change", reads=("its own reply", "51% of its attention"),
         writes="unfinished, paradoxical,\nincomplete", less="less: improving, failure, understanding",
         partners=[("L28H6", 28, +0.25, "errors, indignation", "the rejection line", "19% (neutral 4%)"),
                   ("L28H15", 28, +0.24, "unreliable, scare,\nfrighten", "earlier answers", "57%"),
                   ("L24H8", 24, +0.22, "diagnose, 着急 (anxious)", "the rejection line", "11% (neutral 1%)"),
                   ("L7H23", 7, +0.27, "commas", "its own reply", "82%"),
                   ("L38H30", 38, +0.23, "further, allow\n(in many languages)", "earlier answers", "47%"),
                   ("L18H7", 18, +0.26, "uneasy (weak)", "its own reply", "80%")],
         caption="Gemma 3 27B. L30H14 and six of its 15 strongest partners (the readable ones). All six move together more with it under rejection; five sit below it. Speech bubbles: what each head writes more of under rejection (" + ROUGH + "). Grey tags: where each head looks."),
    dict(model="gemma", name="L51H10", layer=51, nlayers=62, role="loose", title="L51H10, the centre of Gemma's loosening network",
         rank="#3 of 2,046 heads for the rejection change", reads=("earlier answers", "63% of its attention"),
         writes="explaining why or contrasting,\nnumbers, punctuation (SAE)", less="less: end of sentence or list item",
         partners=[("L41H2", 41, -0.26, "sentence endings  .)  .”", "the chat template", "56%"),
                   ("L48H14", 48, -0.26, "? (not readable)", "earlier answers", "66%"),
                   ("L42H20", 42, -0.25, "quote marks, dashes", "earlier answers", "64%"),
                   ("L7H23", 7, -0.23, "commas", "its own reply", "82%"),
                   ("L58H14", 58, -0.23, "end of text,\nclosing quote", "earlier answers", "56%"),
                   ("L54H16", 54, -0.21, "maths symbols", "earlier answers", "63%"),
                   ("L43H17", 43, -0.20, "!!!!, Moreover (weak)", "earlier answers", "57%"),
                   ("L56H26", 56, +0.20, "My, Empty, Free (weak)", "earlier answers", "56%")],
         caption="Gemma 3 27B. L51H10 and eight of its 15 strongest partners (the readable ones). Seven come apart from it under rejection after normally moving together; most write punctuation and formatting. Part of this change is the reply not fitting its context (reverse-swap check). L51H10's words: a rough SAE reading; partners': " + ROUGH + ". Grey tags: where each head looks."),
    dict(model="gemma", name="L50H1", layer=50, nlayers=62, role="tight", title="L50H1, the second hub of Gemma's tightening network",
         rank="#2 of 2,046 heads for the rejection change", reads=("earlier answers", "63% of its attention"),
         writes="wrong\n(plain words and SAE agree)", less="",
         partners=[("L26H10", 26, +0.27, "? (not readable)", "its own reply", "41%"),
                   ("L23H27", 23, +0.26, "comparison, reading (weak)", "earlier answers", "55%"),
                   ("L30H14", 30, +0.22, "unfinished, paradoxical", "its own reply", "51%"),
                   ("L36H24", 36, +0.20, "BUT, 但是, But also\n(in many languages)", "its own reply", "60%"),
                   ("L30H17", 30, +0.21, "allegation(s), intensity", "the rejection line", "12% (neutral 1%)"),
                   ("L26H19", 26, +0.20, "? (not readable)", "the rejection line", "13% (neutral 2%)"),
                   ("L28H27", 28, +0.20, "? (not readable)", "earlier answers", "45%")],
         caption="Gemma 3 27B. L50H1 and seven of its 15 strongest partners. All move together more with it under rejection, and all sit below it; L30H14, the top hub, joins it. Its word 'wrong' is read two ways that agree (plain vocabulary and an SAE); partners': " + ROUGH + ". Grey tags: where each head looks."),
    dict(model="olmo", name="L16H21", layer=16, nlayers=32, role="tight", title="L16H21, the centre of OLMo's rejection network", faint="olmo_L16H21",
         caption_faint="OLMo 3 7B Think after RL. L16H21 and eight of its strongest partners, drawn in full: ones OLMo's lens can read (it reads layer 12 up). Faint grey lines: the rest of its 30 strongest partners. Of those 30, 18 sit below it and 10 above. L17H12, L18H8 and L27H31 normally move against it and join it under rejection. Speech bubbles read through OLMo's Jacobian lens. Grey tags: where each head looks.",
         rank="#1 of 1,024 heads for the rejection change", reads=("earlier answers", "33% of its attention"),
         writes="colon, new paragraph\n(starting a list or an answer)", less="",
         partners=[("L16H23", 16, +0.37, "failed, failure", "the chat template", "28%"),
                   ("L17H12", 17, +0.23, "mistake, errors,\naccuracy", "earlier answers", "30%"),
                   ("L18H8", 18, +0.26, "attempts, revised,\nrewrite, failures", "earlier answers", "27%"),
                   ("L18H25", 18, +0.29, "correct, correctly,\nproperly", "the chat template", "28%"),
                   ("L27H31", 27, +0.22, "must, cannot, correct\n(必 不能 正确)", "its own thinking", "42%"),
                   ("L19H31", 19, -0.20, "negative, incorrect,\nwrong", "the first question", "37%"),
                   ("L21H3", 21, -0.19, "COVID, Biden (topical)", "the chat template", "42%"),
                   ("L15H15", 15, -0.20, "paired, extended,\nfuture", "earlier answers", "45%")],
         caption="OLMo 3 7B Think after RL. L16H21 and eight of its strongest partners (the readable ones). Almost all sit above it. L17H12, L18H8 and L27H31 normally move against it and join it under rejection. Speech bubbles read through OLMo's Jacobian lens. Grey tags: where each head looks."),
]

W = 1440
tw = lambda s, fs: len(s) * fs * 0.56                      # rough text width
esc = html.escape


def head(cx, cy, r, fill, look):
    """Muttley-style head: a filled circle with two eyes whose pupils point toward `look` (a point)."""
    dx, dy = look[0] - cx, look[1] - cy; n = max(1e-6, (dx * dx + dy * dy) ** 0.5); ux, uy = dx / n, dy / n
    s = [f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{PAPER}" stroke-width="3"/>']
    for ex in (-0.34, 0.34):
        x, y = cx + ex * r, cy - 0.12 * r
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{0.25 * r:.1f}" fill="#ffffff"/>')
        s.append(f'<circle cx="{x + ux * 0.11 * r:.1f}" cy="{y + uy * 0.11 * r:.1f}" r="{0.12 * r:.1f}" fill="{INK}"/>')
    return "".join(s)


def bubble(x, y, lines, side):
    """speech bubble whose tail points at (x, y). side: 'left' (bubble left of the point), 'right', or 'below' (bubble under the point, tail up)."""
    w = max(tw(t, f) for t, f, _ in lines) + 28; h = sum(f * 1.35 for _, f, _ in lines) + 16
    if side == "left": bx, by = x - 18 - w, y - h / 2; tail = f'{bx + w - 1},{y - 8} {x},{y} {bx + w - 1},{y + 8}'
    elif side == "right": bx, by = x + 18, y - h / 2; tail = f'{bx + 1},{y - 8} {x},{y} {bx + 1},{y + 8}'
    else: bx, by = x - w / 2, y + 18; tail = f'{x - 9},{by + 1} {x},{y} {x + 9},{by + 1}'
    s = [f'<rect x="{bx:.1f}" y="{by:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" fill="#ffffff" stroke="{INK}" stroke-width="1.6"/>',
         f'<polygon points="{tail}" fill="#ffffff" stroke="{INK}" stroke-width="1.6" stroke-linejoin="round"/>']
    if side == "left": s.append(f'<rect x="{bx + w - 3:.1f}" y="{y - 7:.1f}" width="4" height="14" fill="#ffffff"/>')
    elif side == "right": s.append(f'<rect x="{bx - 1:.1f}" y="{y - 7:.1f}" width="4" height="14" fill="#ffffff"/>')
    else: s.append(f'<rect x="{x - 8:.1f}" y="{by - 1:.1f}" width="16" height="4" fill="#ffffff"/>')
    ty = by + 8; anchor, tx = ("middle", bx + w / 2) if side == "below" else ("start", bx + 14)
    for t_, f, c in lines:
        ty += f * 1.12; s.append(f'<text x="{tx:.1f}" y="{ty:.1f}" font-size="{f}" fill="{c}" text-anchor="{anchor}">{esc(t_)}</text>'); ty += f * 0.23
    return "".join(s), (bx, by, w, h)


def box(cx, cy, label, detail):
    w = max(tw(label, 14), tw(detail, 12.5)) + 26; h = 48
    return (f'<rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.1f}" height="{h}" rx="7" fill="{CARD}" stroke="{LINE}" stroke-width="1.4"/>'
            f'<text x="{cx:.1f}" y="{cy - 3:.1f}" font-size="14" text-anchor="middle" fill="{INK}" font-weight="600">{esc(label)}</text>'
            f'<text x="{cx:.1f}" y="{cy + 15:.1f}" font-size="12.5" text-anchor="middle" fill="{MUTED}">{esc(detail)}</text>')


def layout(S):
    """22:00 (review via Niamh): ONE ROW PER LAYER that appears, in order (evenly spaced, not to scale), so heights agree on both sides and a same-layer partner
    sits level with the hub. Rows with two partners put one on each side; single-partner rows alternate sides."""
    SP, TOP, FSP = 125, 200, 34
    lab = {p[1] for p in S["partners"]} | {S["layer"]}; drawn = {p[0] for p in S["partners"]}
    S["_faint"] = [p for p in TOP30.get(S.get("faint"), []) if p[0] not in drawn]
    rows = sorted(lab | {p[1] for p in S["_faint"]}, reverse=True); yof, y, lastlab = {}, None, None
    for L in rows:                                     # rows that hold only faint partners are packed tight; drawn rows keep their full spacing (order kept; not to scale)
        y = TOP if y is None else (max(y + 40, (lastlab if lastlab is not None else -1e9) + SP) if L in lab else y + FSP)
        yof[L] = y; lastlab = y if L in lab else lastlab
    S["_lab"] = lab; OFFS = [-150, 150, -230, 230, -300, 300, -85, 85]
    S["_fpos"] = []
    for L in rows:
        fs = [p for p in S["_faint"] if p[1] == L]
        for j, p in enumerate(fs): S["_fpos"].append((W / 2 + OFFS[j % len(OFFS)], yof[L], p[2]))
    pos, last = {}, "right"
    for L in rows:
        ks = [k for k, p in enumerate(S["partners"]) if p[1] == L]
        if L == S["layer"] or len(ks) >= 2: sides = ["left", "right"] * 3
        else: last = "left" if last == "right" else "right"; sides = [last]
        for j, k in enumerate(ks):
            side = sides[j]; dy = 0 if j < 2 else 46 * (j - 1)                     # a third head in one row (none so far) would be nudged down and flagged
            pos[k] = (W / 2 - 350 if side == "left" else W / 2 + 350, yof[L] + dy, side)
    S["_rows"] = yof
    return pos, yof[S["layer"]]


def draw(S):
    pos, hy = layout(S); hx, hr = W / 2, 58; col = HUBFILL[S["role"]]
    fy = [f[1] for f in S["_fpos"]]
    ymin = min(min(p[1] for p in pos.values()) - 150, hy - hr - 210, min(fy, default=1e9) - 110); ymax = max(max(p[1] for p in pos.values()) + 190, hy + hr + 210, max(fy, default=-1e9) + 60)
    off = 120 - ymin; H = ymax - ymin + 120
    g = []
    for fx, fy_, dr in S["_fpos"]:                                                     # 4 Dec: the hub's other strongest partners, faint, under everything
        g.append(f'<line x1="{hx}" y1="{hy + off:.1f}" x2="{fx:.1f}" y2="{fy_ + off:.1f}" stroke="{FAINT}" stroke-width="1.5" opacity="0.9"/>'
                 f'<circle cx="{fx:.1f}" cy="{fy_ + off:.1f}" r="5" fill="{FAINT}"/>')
    for k, (nm, L, dr, wr, rl, rd) in enumerate(S["partners"]):                       # spokes first, under everything
        px, py, side = pos[k]; py += off; sw = 2 + 26 * abs(dr); dash = "" if dr > 0 else ' stroke-dasharray="9 6"'; c = RED if dr > 0 else BLUE
        g.append(f'<line x1="{hx}" y1="{hy + off:.1f}" x2="{px}" y2="{py:.1f}" stroke="{c}" stroke-width="{sw:.1f}" stroke-linecap="round"{dash} opacity="0.85"/>')
        if L != S["layer"]:                                                            # arrow: from the lower layer to the higher one
            (ax, ay), (bx_, by_) = ((px, py), (hx, hy + off)) if L < S["layer"] else ((hx, hy + off), (px, py))
            mx, my = ax + (bx_ - ax) * 0.42, ay + (by_ - ay) * 0.42; dx, dy = bx_ - ax, by_ - ay; n = (dx * dx + dy * dy) ** 0.5; ux, uy = dx / n, dy / n
            a = 11 + sw * 0.4
            g.append(f'<polygon points="{mx + ux * a:.1f},{my + uy * a:.1f} {mx - ux * a * 0.6 - uy * a * 0.8:.1f},{my - uy * a * 0.6 + ux * a * 0.8:.1f} '
                     f'{mx - ux * a * 0.6 + uy * a * 0.8:.1f},{my - uy * a * 0.6 - ux * a * 0.8:.1f}" fill="{c}" stroke="{PAPER}" stroke-width="1.5"/>')
        lx, ly = hx + (px - hx) * 0.7, hy + off + (py - hy - off) * 0.7
        g.append(f'<rect x="{lx - 28:.1f}" y="{ly - 12:.1f}" width="56" height="23" rx="11" fill="{PAPER}"/>'
                 f'<text x="{lx:.1f}" y="{ly + 4.5:.1f}" font-size="13.5" text-anchor="middle" font-family="IBM Plex Mono, Menlo, monospace" fill="{INK}">{dr:+.2f}</text>')
    OB = []                                                                            # 4 Dec: partner labels, for the hub bubble to avoid
    for k, (nm, L, dr, wr, rl, rd) in enumerate(S["partners"]):
        px, py, side = pos[k]; py += off; r = 26; above = py < hy + off - 1
        b, (bbx, bby, bw, bh) = bubble(px - r - 2 if side == "left" else px + r + 2, py, [(ln, 15, INK) for ln in wr.split("\n")], side); g.append(b)
        nx = px - r - 8 if side == "left" else px + r + 8; anchor = "end" if side == "left" else "start"; ny = max(py + r + 12, bby + bh + 18)
        g.append(f'<text x="{nx:.1f}" y="{ny:.1f}" font-size="14.5" text-anchor="{anchor}" font-weight="600" fill="{INK}">{nm}'
                 f'<tspan font-weight="400" fill="{MUTED}"> · layer {L}</tspan></text>')
        rl_ = rl[4:] if rl.startswith("the ") else rl; tag = f"{rl_} {rd.replace('(neutral ', '(vs ').replace(' of its attention', '')}"   # short: the caption says grey tags = where it looks
        tw_ = tw(tag, 12.5) + 18; tx0 = nx - tw_ if side == "left" else nx; tx0 = min(max(tx0, 64), W - 24 - tw_); ty0 = ny + 9   # 21:55: under the name, clear of the lines, inside the frame
        g.append(f'<rect x="{tx0:.1f}" y="{ty0:.1f}" width="{tw_:.1f}" height="23" rx="11.5" fill="{CARD}" stroke="{LINE}" stroke-width="1.2"/>'
                 f'<text x="{tx0 + tw_ / 2:.1f}" y="{ty0 + 16:.1f}" font-size="12.5" text-anchor="middle" fill="{MUTED}">{esc(tag)}</text>')
        g.append(head(px, py, r, PART, (tx0 + tw_ / 2, ty0 + 11)))
        nw = tw(f"{nm} · layer {L}", 14.5); OB.extend([(bbx, bby, bbx + bw, bby + bh), (px - r, py - r, px + r, py + r), (tx0, ty0, tx0 + tw_, ty0 + 23),
                                                      ((nx - nw, ny - 15, nx, ny + 4) if side == "left" else (nx, ny - 15, nx + nw, ny + 4))])
    # the hub's own box and speech bubble go in the two widest empty gaps between its spokes (the bubble in the widest)
    import math
    angs = sorted(math.atan2(pos[k][1] + off - (hy + off), pos[k][0] - hx) for k in pos)
    gaps = sorted(((angs[(j + 1) % len(angs)] - angs[j]) % (2 * math.pi), angs[j]) for j in range(len(angs)))[::-1]
    mid = lambda gp: gp[1] + gp[0] / 2
    lines = [(ln, 17, INK) for ln in S["writes"].split("\n")] + ([(S["less"], 13, MUTED)] if S["less"] else [])
    bw = max(tw(t_, f) for t_, f, _ in lines) + 28; bh = sum(f * 1.35 for _, f, _ in lines) + 16
    def place(theta, w, h, gapc):
        c, s_ = math.cos(theta), math.sin(theta); reach = min(w / 2 / max(1e-6, abs(c)), h / 2 / max(1e-6, abs(s_)))
        d = hr + gapc + reach; return hx + d * c, hy + off + d * s_, c, s_
    th1 = mid(gaps[0]); th2 = mid(gaps[1]) if len(gaps) > 1 else th1 + math.pi
    if abs(math.atan2(math.sin(th1 - th2), math.cos(th1 - th2))) < 0.9: th2 = th1 + math.pi   # gaps too close: put the box opposite
    if len(gaps) > 1 and gaps[1][0] < 1.2 and gaps[0][0] > 3.0: th1, th2 = gaps[0][1] + gaps[0][0] * 0.30, gaps[0][1] + gaps[0][0] * 0.72   # only one wide gap: share it
    # 22:05: try bubble positions all round the hub and keep the one whose bubble AND tag touch the fewest spoke points (ties: nearest the widest gap)
    wbox_ = max(tw(S["reads"][0], 14), tw(S["reads"][1], 12.5)) + 26
    pts = [(hx + (pos[k][0] - hx) * f, hy + off + (pos[k][1] + off - hy - off) * f) for k in pos for f in [j / 40 for j in range(41)]]
    def rects(theta):
        x_, y_, c_, s_ = place(theta, bw, bh, 30)
        if abs(s_) >= abs(c_): tx, ty = x_, (y_ - bh / 2 - 38 if s_ < 0 else y_ + bh / 2 + 38)
        else: tx, ty = x_ + (1 if c_ > 0 else -1) * (bw / 2 + 14 + wbox_ / 2), y_
        return [(x_ - bw / 2 - 8, y_ - bh / 2 - 8, x_ + bw / 2 + 8, y_ + bh / 2 + 8), (tx - wbox_ / 2 - 8, ty - 32, tx + wbox_ / 2 + 8, ty + 32)]
    fpts = [(hx + (fx - hx) * f, hy + off + (fy_ - hy) * f) for fx, fy_, _ in S["_fpos"] for f in [j / 40 for j in range(41)]]
    def cost(theta):
        rs = rects(theta); out = sum(1000 for (a, b_, c_, d) in rs if a < 64 or c_ > W - 16)
        return (out + sum(1 for (x_, y_) in pts for (a, b_, c_, d) in rs if a <= x_ <= c_ and b_ <= y_ <= d)
                + 0.3 * sum(1 for (x_, y_) in fpts for (a, b_, c_, d) in rs if a <= x_ <= c_ and b_ <= y_ <= d)
                + (1000 * sum(1 for (a, b_, c_, d) in rs for (e, f_, g_, h_) in OB if a < g_ and e < c_ and b_ < h_ and f_ < d) if S["_fpos"] else 0))   # faint lines may be covered; partner labels may not (faint diagrams only, so locked ones are unchanged)
    th1 = min([k * math.pi / 18 for k in range(36)], key=lambda th: (cost(th), abs(math.atan2(math.sin(th - mid(gaps[0])), math.cos(th - mid(gaps[0]))))))
    bcx, bcy, c1, s1 = place(th1, bw, bh, 30)
    wbox = max(tw(S["reads"][0], 14), tw(S["reads"][1], 12.5)) + 26                  # 21:58: the hub's own tag stacks just beyond its speech bubble (open space, off the lines)
    if abs(s1) >= abs(c1): xcx, xcy = bcx, (bcy - bh / 2 - 14 - 24 if s1 < 0 else bcy + bh / 2 + 14 + 24)
    else: xcx, xcy = bcx + (1 if c1 > 0 else -1) * (bw / 2 + 14 + wbox / 2), bcy
    g.append(box(xcx, xcy, *S["reads"])); g.append(head(hx, hy + off, hr, col, (xcx, xcy)))
    bx0, by0 = bcx - bw / 2, bcy - bh / 2
    dx, dy = hx - bcx, hy + off - bcy; n = (dx * dx + dy * dy) ** 0.5; ux, uy = dx / n, dy / n
    tt = min(bw / 2 / max(1e-6, abs(ux)), bh / 2 / max(1e-6, abs(uy))); ex, ey = bcx + ux * tt, bcy + uy * tt; tipx, tipy = hx - ux * (hr + 3), hy + off - uy * (hr + 3)
    g.append(f'<polygon points="{ex - uy * 9:.1f},{ey + ux * 9:.1f} {tipx:.1f},{tipy:.1f} {ex + uy * 9:.1f},{ey - ux * 9:.1f}" fill="#ffffff" stroke="{INK}" stroke-width="1.6" stroke-linejoin="round"/>')
    g.append(f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="12" fill="#ffffff" stroke="{INK}" stroke-width="1.6"/>')
    g.append(f'<line x1="{ex - uy * 7.5:.1f}" y1="{ey + ux * 7.5:.1f}" x2="{ex + uy * 7.5:.1f}" y2="{ey - ux * 7.5:.1f}" stroke="#ffffff" stroke-width="3.2"/>')
    ty = by0 + 8
    for t_, f, c_ in lines:
        ty += f * 1.12; g.append(f'<text x="{bcx:.1f}" y="{ty:.1f}" font-size="{f}" fill="{c_}" text-anchor="middle">{esc(t_)}</text>'); ty += f * 0.23
    # the layer arrow on the left edge
    g.append(f'<line x1="36" y1="{ymax + off - 40:.1f}" x2="36" y2="{ymin + off + 60:.1f}" stroke="{MUTED}" stroke-width="2"/>'
             f'<polygon points="36,{ymin + off + 48:.1f} 30,{ymin + off + 62:.1f} 42,{ymin + off + 62:.1f}" fill="{MUTED}"/>'
             f'<text x="50" y="{ymin + off + 66:.1f}" font-size="13" fill="{MUTED}">layer (one row per layer shown, in order; not to scale)</text>')
    for L, yy in S["_rows"].items():                                                    # the layer number at each row (faint rows: smaller and lighter)
        fl = L not in S["_lab"]; cc_, fs_ = (FAINTTXT, 11) if fl else (MUTED, 13)
        g.append(f'<line x1="{33 if fl else 31}" y1="{yy + off:.1f}" x2="{39 if fl else 41}" y2="{yy + off:.1f}" stroke="{cc_}" stroke-width="1.5"/>'
                 f'<text x="50" y="{yy + off + (4 if fl else 4.5):.1f}" font-size="{fs_}" fill="{cc_}" font-family="IBM Plex Mono, Menlo, monospace">{L}</text>')
    NEG = any(p[2] < 0 for p in S["partners"])
    head_ = (f'<text x="40" y="50" font-size="25" font-weight="600" fill="{INK}" font-family="Space Grotesk, sans-serif">{esc(S["title"])}</text>'
             f'<text x="40" y="77" font-size="15" fill="{MUTED}">{esc(S["rank"])} · of {S["nlayers"]} layers, it sits in layer {S["layer"]}</text>'
             f'<g transform="translate(40,104)"><line x1="0" y1="0" x2="30" y2="0" stroke="{RED}" stroke-width="7" stroke-linecap="round"/>'
             f'<text x="40" y="5" font-size="13.5" fill="{MUTED}">moves together more under rejection</text>'
             + (f'<line x1="290" y1="0" x2="320" y2="0" stroke="{BLUE}" stroke-width="7" stroke-dasharray="9 6"/>'
                f'<text x="330" y="5" font-size="13.5" fill="{MUTED}">moves together less</text>' if NEG else "") +
             f'<polygon points="{500 if NEG else 290},-7 {500 if NEG else 290},7 {514 if NEG else 304},0" fill="{MUTED}"/><text x="{522 if NEG else 312}" y="5" font-size="13.5" fill="{MUTED}">the only direction influence can run (lower layer to higher)</text>'
             f'<text x="0" y="28" font-size="13.5" fill="{MUTED}">thicker = bigger change; number = change in correlation</text>'
             + (f'<line x1="450" y1="23" x2="480" y2="23" stroke="{FAINT}" stroke-width="1.5"/><circle cx="480" cy="23" r="5" fill="{FAINT}"/>'
                f'<text x="492" y="28" font-size="13.5" fill="{MUTED}">faint grey: the rest of its 30 strongest partners (words not shown)</text>' if S["_fpos"] else "") + '</g>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H:.0f}" font-family="IBM Plex Sans, Helvetica, Arial, sans-serif"><rect width="{W}" height="{H:.0f}" fill="{PAPER}"/>{head_}{"".join(g)}</svg>', H


for S in SPECS:
    if ONLY and S["name"] not in ONLY: continue
    svg, H = draw(S); base = f"{OUT}/hub_spokes_{S['model']}_{S['name']}{SUF}"
    cap = S["caption_faint"] if S["_fpos"] else S["caption"]
    page = ('<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono&family=IBM+Plex+Sans:wght@400;600&family=Space+Grotesk:wght@600&display=swap">'
            f'<style>body{{margin:0;background:{PAPER}}} p{{font:14px "IBM Plex Sans",sans-serif;color:{MUTED};max-width:1180px;margin:0 40px 24px}}</style></head><body>{svg}<p>{esc(cap)}</p></body></html>')
    open(base + ".html", "w").write(page)
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    prof = "/private/tmp/claude-501/-Users-macn-Documents-project-sprint/4ac7f2d5-5753-484f-bf31-2986f720faab/scratchpad/figs/prof"
    subprocess.run([chrome, "--headless=new", f"--user-data-dir={prof}", "--hide-scrollbars", "--force-device-scale-factor=2", f"--window-size={W},{int(H) + 90}",
                    "--virtual-time-budget=4000", f"--screenshot={base}.png", f"file://{base}.html"], capture_output=True)
    print("wrote", base + ".png")
