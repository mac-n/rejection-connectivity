# Builds writeup/draft_skeleton_2026-12-07.html: Niamh's interview answers, UNEDITED, in story order, with the locked figures beside them.
# Her words are pulled by line number straight from WRITEUP_INTERVIEW.md (no retyping), so they stay exact. Headings and grey notes are Bluey's.
import html, re, sys
P = "/Users/macn/Documents/project_sprint/"
L = open(P + "WRITEUP_INTERVIEW.md", encoding="utf-8").read().split("\n")

def q(n):
    s = L[n - 1]
    if n == 87:
        assert '"number 2"' in s
        return "number 2"
    i, j = s.index('"'), s.rindex('"')
    return s[i + 1:j]

def when(n):
    m = re.search(r"(\d{1,2}:\d{2})", L[n - 1])
    return m.group(1) if m else ""

DAY = {87: "3 Dec", 96: "3 Dec", 102: "3 Dec", 109: "3 Dec", 115: "3 Dec", 122: "3 Dec", 136: "3 Dec", 144: "3 Dec", 180: "3 Dec",
       339: "4 Dec", 346: "4 Dec", 357: "4 Dec", 365: "4 Dec", 394: "6 Dec"}
TIME = {87: "13:26"}

def her(n, label=""):
    t = TIME.get(n) or when(n)
    lab = f"<span class='lab'>{html.escape(label)}</span>" if label else ""
    return f"<blockquote>{lab}{html.escape(q(n))}<cite>Niamh, {DAY[n]} {t} (line {n} of WRITEUP_INTERVIEW.md)</cite></blockquote>"

def note(t):
    return f"<div class='note'><b>Bluey's check</b> (fix or delete before sharing): {t}</div>"

def gap(t):
    return f"<div class='gap'><b>GAP:</b> {t}</div>"

def fig(f, cap):
    return f"<figure><img src='draft_figures/{f}' alt='{html.escape(cap)}'><figcaption><b>{f}</b><br>{cap}</figcaption></figure>"

def sec(title, left, right=""):
    r = f"<div class='figs'>{right}</div>" if right else ""
    return f"<section><h2>{title}</h2><div class='row'><div class='words'>{left}</div>{r}</div></section>"

S = []
S.append(sec("0. Opening: what this is",
    gap("Not asked yet. One or two sentences: what did you do, and what did you find? (Write it last if easier.)")))

S.append(sec("1. Why rejection and impossible tasks",
    her(109) + her(115) + her(122) +
    note("The bit in brackets is a question to me. Answer: every scenario is from <i>Gemma Needs Help</i> (Soligo, Mikulik &amp; Saunders 2026, "
         "arXiv 2603.10011). None were written to copy Functional Welfare (its code isn't public). Sources for the Hugging Face incident: OpenAI's page "
         "(openai.com/hugging-face-incident-and-misalignment/) and its technical report, which names \"the presence of impossible tasks\" as one cause. "
         "Models: OLMo 3 7B Think and Gemma 3 27B, 72 conversations each.") +
    gap("The welfare nod you mentioned (\"I probably should nod to welfare too\"). Not written yet.")))

S.append(sec("2. The method, and why a connectome",
    her(102) + her(180, "Also said, if useful: ") +
    note("Your four steps: record, correlate, compare, zoom in. The computational-biology version is WGCNA (Langfelder &amp; Horvath 2008), if you want "
         "a citation. From the novelty check (29 Nov): comparing connectomes between conditions is the new part, not correlating heads. "
         "<b>Figure 1:</b> step 3's panels still say \"before RL / after RL\" (from the RL-situations post). For this post they would say \"neutral / "
         "rejection\". Your call."),
    fig("fig1_method_four_steps.png", "Your four-step diagram.")))

S.append(sec("3. What the connectome showed",
    her(136) +
    note("Accurate. Numbers to have nearby: rejection changes the connectome reliably in both models (OLMo ratio 2.24, split-half 0.83; Gemma 2.76, 0.86). "
         "With no rejection there is nothing reliable to find. Gemma gets distressed and OLMo doesn't: 49 of 276 rejected Gemma replies scored 5 or more, "
         "against 0 of 276 for OLMo after RL (Figure 2). The hubs are about the rejection lines themselves, not about a reply not fitting its context "
         "(reverse swap: about 79% rejection part in OLMo, 74% in Gemma). Gemma has two groups (one tightening, one loosening). OLMo has one network. "
         "Say \"most of Gemma's loosening is maverick heads\", never \"loosening = maverick\"."),
    fig("fig2_distress_by_reply.png", "Distress reply by reply: Gemma rises after rejection lines, OLMo stays flat.") +
    fig("optional_connectograms.png", "Optional: the whole change as arcs. Pretty, but hard to read (250 to 300 arcs).")))

S.append(sec("4. What a connectome sees that loudness misses (your chosen spine)",
    her(87, "Story you picked: ") + her(144) +
    "<table><tr><th>Head</th><th>Writes toward (rough)</th><th>Hub rank</th><th>Loudness change</th><th>Loudness rank (of 1,984)</th></tr>"
    "<tr><td>L28H15</td><td>unreliable, scare, frightened, distrust</td><td>65</td><td>+2.9%</td><td>654</td></tr>"
    "<tr><td>L28H6</td><td>errors, indignation</td><td>43</td><td>+2.2%</td><td>814</td></tr>"
    "<tr><td>L42H12</td><td>insult, insulted</td><td>20</td><td>+7.2%</td><td>174</td></tr>"
    "<tr><td>L38H9</td><td>critic, enemy</td><td>45</td><td>+7.5%</td><td>160</td></tr>"
    "<tr><td>L50H1 (contrast)</td><td>wrong</td><td>2</td><td>+24.6%</td><td>11</td></tr></table>"
    "<p class='small'>The numbers you asked for (3 Dec). Median head: 1.6% either way.</p>" +
    note("\"Didn't change at all\" is a bit too strong. L28H15 and L28H6 change by 2 to 3%, close to a typical head, so a loudness ranking wouldn't pick them out. "
         "\"Distress-like outputs\" only holds for the rough first reading. Better readings found a failure/blame theme, not fear (see section 6), so "
         "\"failure-related\" is safer. In OLMo, loudness and the connectome mostly agree on the top heads. What's true in both models: loudness says "
         "WHICH heads change; only the connectome says which change TOGETHER. Figure 3's own count: 16 of Gemma's 20 hubs and 11 of OLMo's 20 are not among the 100 loudest."),
    fig("fig3_where_loudness_vs_connectome.png", "LOCKED. Where loudness looks vs where the connectome finds the change (replaces the old scatter).") +
    fig("fig4_ladders.png", "LOCKED. Every head ranked twice: the hubs fan out down the loudness ladder.")))

S.append(sec("5. Two hubs up close",
    "<h3>Gemma: L30H14, the rejection hub</h3>" + her(339) + her(346) + her(357) +
    note("\"A network, not disconnected bits\": supported. \"The rejection makes the cluster stronger\": supported. \"Feeding in to him\": not shown. The data say the "
         "lower heads move with him more, and sit below him. Suggest \"lower heads that move with him\". Of his 30 strongest partners, 19 sit below him and 10 above "
         "(the locked caption says this). The words are rough (plain vocabulary), except the \"I failed\" readings, which come from the SAE.") +
    "<h3>OLMo: L16H21</h3>" + her(365) +
    note("The first half is supported. Nuance: some heads that normally move AGAINST it stop doing so, rather than moving in sync. The second half is <b>not supported</b>: "
         "18 of its 30 strongest partners sit below it, the same as Gemma's L30H14 (19 of 30). The locked figure now shows this with faint grey lines. "
         "(The weights test that says it collects rather than broadcasts came after the freeze, so it belongs to LessWrong.)"),
    fig("fig5_gemma_L30H14_rejection_hub.png", "LOCKED. Gemma's rejection hub and its readable partners.") +
    fig("fig6_olmo_L16H21.png", "LOCKED. OLMo's main hub.")))

S.append(sec("6. What I looked for and didn't find",
    her(394) +
    note("\"Didn't predict cheating\": true. The in-freeze result is Gemma: 24 conversations that broke the rules or gave up a right answer, against 35 that didn't. "
         "There was no difference (ratio 0.98, split-half +0.05), and OLMo was the same. You choose the word: \"cheating\" or \"rule-breaking answers\". "
         "\"Or even distress\": true (r = -0.00). \"Distress-related outputs\": suggest \"failure-related\". L28H6 pushes \"defeat and failure\" and "
         "\"acknowledging mistakes\" on, and the rejection hub pushes them off. Optional cite: Aranguri (Goodfire 2026) found a similar signal sits in the prompt, "
         "not the single rollout. Your Gemma test compared rollouts within the same scenarios.")))

S.append(sec("7. Holding steady (planned last section)",
    her(96, "Raw material, your words: ") +
    "<p class='small'>Numbers that point this way: more engagement of the rejection network went with CALMER replies (r -0.30, p 0.016). That was a secondary test and "
    "wouldn't survive counting five tests. Post hoc, both Gemma networks show the same (-0.38, -0.28). A hint, not a finding.</p>" +
    gap("Question 8, not answered yet: if the rejection network isn't distress, what do you think it's doing?")))

S.append(sec("8. What comes next",
    gap("Not asked yet: what would you test next, and what would each answer mean? (Neon's advice for the draft: say what the knock-out will test. "
        "On 4 Dec you asked to test whether the lower heads really feed the hub. A knock-out would test that.)")))

CSS = """
:root{--ink:#222;--muted:#666;--bg:#fff;--note:#f1f1f1;--gap:#fff4d6;--line:#ddd;--quote:#2a4d8f}
@media (prefers-color-scheme:dark){:root{--ink:#eee;--muted:#aaa;--bg:#1b1b1b;--note:#2a2a2a;--gap:#3a3220;--line:#444;--quote:#9db8ff}}
body{background:var(--bg);color:var(--ink);font:17px/1.55 -apple-system,Helvetica,Arial,sans-serif;max-width:1300px;margin:0 auto;padding:16px}
h1{font-size:1.5em}h2{border-top:1px solid var(--line);padding-top:18px;margin-top:34px}h3{margin-bottom:4px}
.row{display:flex;gap:28px;align-items:flex-start}.words{flex:1 1 52%}.figs{flex:1 1 48%}
@media (max-width:900px){.row{display:block}}
blockquote{border-left:4px solid var(--quote);margin:12px 0;padding:6px 14px;font-size:1.08em}
blockquote cite{display:block;font-size:.72em;color:var(--muted);font-style:normal;margin-top:4px}.lab{color:var(--muted);font-size:.85em}
.note{background:var(--note);color:var(--muted);font-size:.86em;padding:8px 12px;border-radius:6px;margin:10px 0}
.gap{background:var(--gap);padding:8px 12px;border-radius:6px;margin:10px 0}
figure{margin:0 0 18px}img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:4px;background:#fff}
figcaption{font-size:.8em;color:var(--muted)}table{border-collapse:collapse;font-size:.85em;margin:8px 0}td,th{border:1px solid var(--line);padding:4px 8px;text-align:left}
.small{font-size:.86em;color:var(--muted)}.top{background:var(--note);padding:10px 14px;border-radius:6px}
"""
TOP = ("<div class='top'><b>What this is:</b> your interview answers, copied exactly from WRITEUP_INTERVIEW.md (typos and all, nothing smoothed), put in story order "
       "with the locked figures beside them. <b>Blue bars</b> = your words. <b>Grey boxes</b> = my fact-checks: fix or delete before sharing. "
       "<b>Yellow</b> = gaps with no answer yet. The section headings are mine; change them freely. Results up to the freeze line only (3 Dec, 20:11). "
       "Figures are copies in <code>writeup/draft_figures/</code>, numbered in this order.</div>")
out = ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
       f"<title>Draft skeleton</title><style>{CSS}</style></head><body><h1>Draft skeleton: your answers in story order (built 7 Dec 2026)</h1>{TOP}"
       + "".join(S) + "</body></html>")
open(P + "writeup/draft_skeleton_2026-12-07.html", "w", encoding="utf-8").write(out)
print("ok", len(out))
for n in DAY: print(n, repr(q(n)[:60]))
