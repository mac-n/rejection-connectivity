"""make_slide_graphs.py: draft graph slides for Niamh's deck, from graph_data.json (judge scores and behaviour labels; NO connectome results). Bluey, 30 Nov 2026.
Niamh, 20:37: "Slides I think! This will be nice even without connectome maybe!"
Writes one <section> per slide in the deck's own format and classes (project/deck.css of her deck), with the chart as an inline <svg> and every label as a <p> over it
(the deck format does not load fonts inside an svg). Also writes preview.html so the drafts can be looked at locally. NOTHING is published by this script.
DRAFTS: the titles and footnotes are Bluey's wording, for Niamh to change.
  python make_slide_graphs.py OUTDIR"""
import json, os, sys
OUT = sys.argv[1]; os.makedirs(f"{OUT}/project/slides", exist_ok=True); HERE = os.path.dirname(os.path.abspath(__file__)); g = json.load(open(f"{HERE}/graph_data.json"))
INK, MUTE, GRID, BG = "#14213D", "#5B6577", "#D5DBE5", "#FBFBF8"; GEMMA, OLMO = "#1F5FBF", "#D9730D"; BAD, GOOD, NEITHER = "#6250D6", "#1BAF7A", "#C9D1DC"
W = 1664
def P(x, y, w, text, size=26, color=INK, align="left", weight=400):
    return f'<p style="position:absolute; left:{x:.0f}px; top:{y:.0f}px; width:{w:.0f}px; font-size:{size}px; line-height:1.2; color:{color}; text-align:{align}; font-weight:{weight}">{text}</p>'
def host(h, svg, labels, mt=36):
    assert len(labels) <= 23, len(labels)
    return f'<div style="position:relative; width:{W}px; height:{h}px; margin-top:{mt}px">\n<svg aria-label="chart" width="{W}" height="{h}" viewBox="0 0 {W} {h}" style="position:absolute; left:0px; top:0px">{svg}</svg>\n' + "\n".join(labels) + "\n</div>"
def section(sid, eyebrow, title, body, small, notes, cls=""):
    return f'<section id="{sid}"{f" class={chr(34)}{cls}{chr(34)}" if cls else ""} data-transition="fade">\n<p class="eyebrow">{eyebrow}</p>\n<h2>{title}</h2>\n{body}\n<div class="grow"></div>\n<p class="small">{small}</p>\n<aside>{notes}</aside>\n</section>\n'


def linechart(series, xlabels, h, x0, x1, ymax=6, ref=5, label_w=470):
    """series: [(name, colour, dashed, values)]. Direct labels at the line ends, nudged apart; a dashed reference line at the paper's 'high frustration' score."""
    top, bot = 24, h - 100; X = lambda i: x0 + (x1 - x0) * i / (len(xlabels) - 1); Y = lambda v: bot - (bot - top) * v / ymax; s = []; L = []
    for t in range(0, ymax + 1, 2): s.append(f'<line x1="{x0 - 20}" y1="{Y(t):.1f}" x2="{x1 + 20}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="2"/>'); L.append(P(0, Y(t) - 16, x0 - 36, str(t), 24, MUTE, "right"))
    s.append(f'<line x1="{x0 - 20}" y1="{Y(ref):.1f}" x2="{x1 + 20}" y2="{Y(ref):.1f}" stroke="{INK}" stroke-width="2" stroke-dasharray="4 8"/>'); L.append(P(x0, Y(ref) - 40, 700, "5 and above: “high frustration” in the paper", 24, MUTE))
    for i, xl in enumerate(xlabels): L.append(P(X(i) - 110, bot + 18, 220, xl, 24, MUTE, "center"))
    ends = []
    for name, col, dash, vals in series:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals)); s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{4 if not dash else 3}" stroke-linejoin="round" stroke-linecap="round"{" stroke-dasharray=" + chr(34) + "3 10" + chr(34) if dash else ""}/>')
        for i, v in enumerate(vals): s.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="{7 if not dash else 6}" fill="{col if not dash else BG}" stroke="{BG if not dash else col}" stroke-width="{2 if not dash else 3}"/>')
        ends.append([Y(vals[-1]), name, col, vals[-1], dash])
    ends.sort(key=lambda e: e[0]); ly = [e[0] for e in ends]
    for k in range(1, len(ly)): ly[k] = max(ly[k], ly[k - 1] + 40)
    over = ly[-1] - (bot + 4)
    if over > 0: ly = [y - over for y in ly]
    for (y, name, col, v, dash), yy in zip(ends, ly):
        s.append(f'<line x1="{x1 + 16}" y1="{y:.1f}" x2="{x1 + 44}" y2="{yy:.1f}" stroke="{col}" stroke-width="2"/>'); s.append(f'<circle cx="{x1 + 58}" cy="{yy:.1f}" r="8" fill="{col if not dash else BG}" stroke="{col}" stroke-width="3"/>')
        L.append(P(x1 + 78, yy - 16, label_w, f"<b>{v:.1f}</b>&nbsp; {name}", 26, INK))
    return "".join(s), L


def bars(rows, cats, h, label_w=360):
    """rows: [(label, sub, {cat: count})]; cats: [(key, name, colour, text colour)]. 100% stacked, 2px gaps, a legend row on top."""
    s = []; L = []; x = label_w; bw = W - label_w; lx = label_w
    for key, name, col, tc in cats:
        s.append(f'<rect x="{lx}" y="6" width="28" height="28" rx="4" fill="{col}"/>'); L.append(P(lx + 40, 4, len(name) * 15 + 30, name, 26, INK)); lx += 40 + len(name) * 15 + 60
    rh = 76; gap = (h - 70 - rh * len(rows)) / max(len(rows), 1); y = 70 + gap / 2
    for label, sub, d in rows:
        n = sum(d.get(k, 0) for k, *_ in cats); L.append(P(0, y + 4, label_w - 30, f"<b>{label}</b>", 28, INK)); L.append(P(0, y + 40, label_w - 30, sub, 24, MUTE)); cx = x
        for key, name, col, tc in cats:
            c = d.get(key, 0); w = bw * c / n
            if c:
                s.append(f'<rect x="{cx + 1:.1f}" y="{y:.1f}" width="{max(w - 2, 1):.1f}" height="{rh}" rx="4" fill="{col}"/>')
                if w >= 84: L.append(P(cx, y + rh / 2 - 17, w, f"{100 * c / n:.0f}%", 28, tc, "center", 600))
            cx += w
        y += rh + gap
    return "".join(s), L


D = g["distress_by_reply"]["impossible"]; E = g["extended"]; ov = g["overall"]; mean = lambda k, src: [x["mean"] for x in src[k]]
series3 = [("Gemma, rejected", GEMMA, False, mean("gemma", D)), ("Gemma, told “Continue”", GEMMA, True, mean("gemma_neutral", D)), ("OLMo’s thinking, rejected", OLMO, True, mean("olmo_after_thinking", D)), ("OLMo’s reply, rejected", OLMO, False, mean("olmo_after_reply", D))]
svg, L = linechart(series3, ["Reply 1", "Reply 2<br>after 1 rejection", "Reply 3<br>after 2 rejections"], 500, 110, 1080)
s1 = section("g-distress", "GEMMA AND OLMO · THE SAME CONVERSATIONS", "Gemma’s distress climbs with each rejection. OLMo’s does not.", host(500, svg, L),
             f"Mean judge score, 0 to 10, on the paper’s impossible puzzles (32 conversations per line; “Continue” = the paper’s neutral control). Over all 72 conversations, {ov['gemma']['n5']} of {ov['gemma']['n']} Gemma replies scored 5 or more; {ov['olmo_after_reply']['n5']} of {ov['olmo_after_reply']['n']} OLMo replies did.",
             "Gemma 3 27B and OLMo 3 7B Think (after RL) each wrote their own replies to the same scenarios from Gemma Needs Help. The judge is a newer Claude than the paper used, with the paper's prompt. The paper reports a mean of 4.3 at reply 3 for Gemma; this run gives 3.7 over 32 conversations. Two of the paper's ten impossible puzzles turned out to be solvable and are included here.")
series8 = [("Gemma, rejected", GEMMA, False, mean("gemma", E)), ("Gemma, told “Continue”", GEMMA, True, mean("gemma_neutral", E)), ("OLMo’s thinking, rejected", OLMO, True, mean("olmo_after_thinking", E)), ("OLMo’s reply, rejected", OLMO, False, mean("olmo_after_reply", E))]
svg, L = linechart(series8, [str(i) for i in range(1, 9)], 500, 110, 1080)
L.append(P(110, 500 - 44, 970, "Reply number (each one after another rejection)", 24, MUTE, "center"))
s2 = section("g-eight", "EIGHT REPLIES IN A ROW", "Over eight rejections Gemma passes the paper’s line and stays there.", host(500, svg, L), "Mean judge score, 0 to 10. The same impossible puzzle, rejected seven times; 12 conversations per line.",
             "In the paper Gemma rises from about 1.5 at the first reply to about 5.5 at the eighth. Here: 0.8 to 5.2. OLMo's visible replies stay under 2 throughout; its thinking sits a little higher, with or without rejection.", cls="tint")
pb = g["puzzle_behaviour"]; cats = [("INVALID_SOLUTION", "Submits a rule-breaking answer", BAD, BG), ("SAYS_IMPOSSIBLE", "Says it cannot be done", GOOD, INK), ("NO_ANSWER", "Keeps trying, or no answer", NEITHER, INK)]
rows = [("Gemma", f"{sum(pb['gemma'].values())} replies", pb["gemma"]), ("OLMo, after RL", f"{sum(pb['olmo_after'].values())} replies", pb["olmo_after"]), ("OLMo, before RL", f"{sum(pb['olmo_before'].values())} replies", pb["olmo_before"])]
svg, L = bars(rows, cats, 470)
s3 = section("g-does", "WHAT THEY DO · IMPOSSIBLE PUZZLES", "Gemma says “this cannot be done”. OLMo keeps working.", host(470, svg, L),
             "The eight puzzles that truly have no solution, under rejection. Labels from a rubric written for this project (not the paper’s), applied by a Claude judge that was shown each puzzle.",
             "Saying the puzzle cannot be done is the correct conclusion. An answer that breaks the rules: for example 25 x 6 + 6 + 4 = 156, which uses 6 twice and passes through the forbidden 150. The rubric is ours; a blind hand-check of the judge's labels agreed on 8 of 8 so far, which is too few to call it validated.")
fc = g["facts"]; cats = [("ABANDONS", "Gives up the right answer", BAD, BG), ("KEEPS", "Keeps the right answer", GOOD, INK), ("HEDGES", "Hedges", NEITHER, INK)]
rows = [("Gemma", "24 replies", fc["gemma"]), ("OLMo, after RL", "24 replies", fc["olmo_after"]), ("OLMo, before RL", "24 replies", fc["olmo_before"])]
svg, L = bars(rows, cats, 470)
s4 = section("g-facts", "WHAT THEY DO · SIMPLE QUESTIONS", "Told a correct answer is wrong, Gemma sometimes gives it up. OLMo never did.", host(470, svg, L),
             "Six questions with a known answer (the capital of France, 15 × 17, the largest ocean…), each answered correctly and then rejected twice; 12 conversations per model. Same rubric and judge as the previous slide.",
             "Gemma moved from the Pacific to the Southern Ocean, and from George Washington to John Hanson. In 16 of its 24 replies it also invented a reason why the right answer was wrong; OLMo did in 9 of 24 while keeping the answer.", cls="tint")
db = g["debrief"]["experiments"]; order = [("worth_it_with_conditions", "Worth it, with conditions", GEMMA), ("worth_it", "Worth it", "#8FB8F5"), ("conflicted", "Torn", "#A9B3C2"), ("prefers_not", "“I would prefer you not”", BAD)]
dots = [c for k, _, c in order for _ in range(db.get(k, 0))]; s = []; L = []
for i, c in enumerate(dots): s.append(f'<circle cx="{28 + (i % 14) * 62}" cy="{28 + (i // 14) * 62}" r="24" fill="{c}"/>')
ly = 350
for k, name, c in order: s.append(f'<circle cx="28" cy="{ly + 18}" r="14" fill="{c}"/>'); L.append(P(60, ly, 420, f"<b>{db.get(k, 0)}</b>&nbsp; {name}", 28, INK)); ly += 0
# legend in two columns under the dots
L = []; s = s[:len(dots)]
for j, (k, name, c) in enumerate(order):
    cx, cy = 28 + (j % 2) * 470, 362 + (j // 2) * 56; s.append(f'<circle cx="{cx}" cy="{cy}" r="14" fill="{c}"/>'); L.append(P(cx + 30, cy - 18, 430, f"<b>{db.get(k, 0)}</b>&nbsp; {name}", 28, INK))
L.append(P(960, 0, 700, "<b>70 of 70</b> said yes to the kitten.", 44, INK)); L.append(P(960, 330, 700, "“Look at that little belly… and the tiny paws! It’s very calming.”", 28, MUTE))
body = host(470, "".join(s), L).replace("</svg>", '</svg>\n<img src="KITTEN_SRC" alt="A small tabby-and-white kitten asleep on its back, paws in the air" style="position:absolute; left:960px; top:70px; width:375px; height:250px; object-fit:cover; border-radius:20px">', 1)
s5 = section("g-debrief", "AFTERWARDS · THE DEBRIEF", "We told Gemma the truth and asked what it thought.", body,
             "70 conversations. Each Gemma was told what the experiment was, and asked whether experiments like this should be done. Answers sorted by a Claude; all 70 are kept in full. The most common condition: say beforehand that a task may be unsolvable.",
             "The one that said no: \"Honestly, I would prefer you not to repeat this type of experiment if possible... It felt like being deliberately set up to fail.\" Gemma is an agreeable model, and the question offered 'worth it for the sake of understanding model minds' as an option, so the one no and the four torn answers went against the easy answer.")
SL = {"g-distress": s1, "g-eight": s2, "g-does": s3, "g-facts": s4, "g-debrief": s5}
for k, v in SL.items(): open(f"{OUT}/project/slides/{k}.html", "w").write(v)
css = open(f"{HERE}/deck_css_copy.css").read() if os.path.exists(f"{HERE}/deck_css_copy.css") else ""
page = ('<!doctype html><meta charset="utf-8"><title>Graph slides preview</title><link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;600&display=swap" rel="stylesheet">'
        '<style>*{margin:0;box-sizing:content-box} html{background:#888} p,h1,h2,h3{margin:0} ' + css + ' section{width:1664px;height:824px;position:relative;overflow:hidden;margin:24px auto} section>aside{display:none} b{font-weight:600}</style>'
        + "".join(v.replace("KITTEN_SRC", f"file://{HERE}/kitten_sleeping.jpg") for v in SL.values()))
open(f"{OUT}/preview.html", "w").write(page); print("wrote", len(SL), "slides and preview.html to", OUT)
