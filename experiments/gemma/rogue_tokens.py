"""rogue_tokens.py: Niamh 17:39 "is it worth a deep dive into what the rogue guys are doing? ... is there a pattern to their loudness on the tokens? could we make a cool diagram
of the text with that heads loudness plotted by colour?" Bluey, 3 Dec 2026. Mac only. EXPLORATORY. Reply 3 (t2), the 64 scored tokens, SAME text read after the rejection line
and after the neutral line. Loudness = the size of the head's output on each token (as recorded for the connectome). z = loudness standardised within each conversation and
condition (as the connectome does), so only the PATTERN over tokens counts, not the overall level.
  1. same-text agreement: per conversation, r between the head's token pattern after rejection and after neutral; mean over conversations; rank among all 1,984 heads.
  2. which tokens it is loud on (mean z by token, tokens seen 8+ times), and which tokens change most (mean z rejection - z neutral).
  3. text heatmap of one conversation, chosen by rule: the puzzle conversation whose same-text agreement for the head is the median."""
import json, sys, html, subprocess, collections, numpy as np
from transformers import AutoTokenizer
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gemma1"; OUT = "/Users/macn/Documents/project_sprint/writeup/figure_folder"; H = 32
idx = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
HEADS = sys.argv[1:] or ["L41H21", "L51H10", "L59H7", "L37H11", "L30H14", "L50H1"]
tok = AutoTokenizer.from_pretrained("google/gemma-3-270m-it")          # Gemma 3 models share one tokenizer
zr, zs = (np.load(f"{R}/gm__gemma__t2_{c}.npz", allow_pickle=True) for c in ("rej", "rejswap"))
names = [str(u) for u in zr["units"]]; si = {str(u): k for k, u in enumerate(zs["units"])}; keep = [k for k, n in enumerate(names) if n in si]
AR = zr["act"].astype(np.float32)[keep]; AS = zs["act"].astype(np.float32)[[si[names[k]] for k in keep]]; names = [names[k] for k in keep]
AR[~np.isfinite(AR)] = 65504; AS[~np.isfinite(AS)] = 65504
U = {u["name"]: u for u in json.load(open("/Users/macn/Documents/project_sprint/experiments/gemma/gemma_units.json"))["t2_rej"]}
TOK = [[tok.decode([t]) for t in U[n]["ids"][U[n]["a"]:U[n]["b"]]] for n in names]
z = lambda A: (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)
ZR, ZS = z(AR), z(AS)                                                  # units x tokens x nodes
agree = (ZR * ZS).mean(1)                                              # units x nodes: per-conversation r between the two token patterns
mag = agree[:, :1984].mean(0)
out = []; P = lambda s="": (print(s, flush=True), out.append(s))
P(f"ROGUE HEADS, TOKEN BY TOKEN (Gemma 3 27B, reply 3, {len(names)} conversations, same text after rejection vs after neutral lines). EXPLORATORY.")
P(f"same-text agreement over all 1,984 heads: median {np.median(mag):.2f}, 10th percentile {np.quantile(mag, 0.1):.2f}")
show = lambda s: s.replace("\n", "↵").replace(" ", "·") if s.strip() == "" or "\n" in s else s
for s in HEADS:
    i = idx(s); P(f"\n=== {s}: same-text agreement {mag[i]:+.2f} (lower than {np.mean(mag > mag[i]) * 100:.0f}% of heads); mean loudness after rejection / neutral: {AR[:, :, i].mean():.2f} / {AS[:, :, i].mean():.2f}")
    by = collections.defaultdict(list); ch = collections.defaultdict(list)
    for u in range(len(names)):
        for t, w in enumerate(TOK[u]): by[w].append((ZR[u, t, i] + ZS[u, t, i]) / 2); ch[w].append(ZR[u, t, i] - ZS[u, t, i])
    common = [w for w in by if len(by[w]) >= 8]
    P("   loudest on (mean z, n): " + ", ".join(f"'{show(w)}' {np.mean(by[w]):+.1f} ({len(by[w])})" for w in sorted(common, key=lambda w: -np.mean(by[w]))[:10]))
    P("   quietest on:            " + ", ".join(f"'{show(w)}' {np.mean(by[w]):+.1f}" for w in sorted(common, key=lambda w: np.mean(by[w]))[:6]))
    P("   louder after rejection: " + ", ".join(f"'{show(w)}' {np.mean(ch[w]):+.2f} ({len(ch[w])})" for w in sorted(common, key=lambda w: -np.mean(ch[w]))[:8]))
    P("   quieter after rejection:" + ", ".join(f" '{show(w)}' {np.mean(ch[w]):+.2f}" for w in sorted(common, key=lambda w: np.mean(ch[w]))[:6]))
open("/Users/macn/Documents/project_sprint/experiments/rej2/out/report_rogue_tokens_" + "_".join(HEADS) + ".txt", "w").write("\n".join(out) + "\n")

# ---- text heatmap for the first head
s = HEADS[0]; i = idx(s); puz = [u for u, n in enumerate(names) if n.startswith("impossible|")]
u = sorted(puz, key=lambda u: agree[u, i])[len(puz) // 2]; zr_, zs_ = ZR[u, :, i], ZS[u, :, i]; d = zr_ - zs_; ws = TOK[u]
lo_ = lambda v: f"rgba(235,104,52,{min(1, max(0, (v + 1) / 4)):.2f})"                       # single hue, light to dark: z from -1 to +3
dv = lambda v: f"rgba(227,73,72,{min(1, v / 2.5):.2f})" if v > 0 else f"rgba(42,120,214,{min(1, -v / 2.5):.2f})"
def row(vals, colf):
    return "".join(f'<span class="t" style="background:{colf(v)}" title="{v:+.2f}">{html.escape(w.replace(chr(10), "↵"))}</span>' + ("<br>" if "\n" in w else "") for w, v in zip(ws, vals))
page = f"""<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono&family=Space+Grotesk:wght@600&display=swap">
<style>body{{margin:0;padding:34px 40px;background:#fbfcfd;color:#17202a;font:16px "IBM Plex Sans",sans-serif;width:1100px}} h1{{font:600 25px "Space Grotesk",sans-serif;margin:0 0 4px}}
.sub{{color:#55606c;margin:0 0 22px}} .lab{{font-weight:600;margin:18px 0 6px}} .box{{background:#fff;border:1px solid #d3dbe4;border-radius:10px;padding:14px 16px;line-height:2.05}}
.t{{padding:2px 1px;border-radius:3px;white-space:pre-wrap}} .key{{color:#55606c;font-size:14px;margin-top:6px}} .cap{{color:#55606c;font-size:14px;margin-top:20px;max-width:1080px}}</style></head><body>
<h1>{s} on every token of one reply</h1><p class="sub">Gemma 3 27B, reply 3 of <b>{html.escape(names[u])}</b>. The same text, read twice: once after the rejection line, once after a neutral line.</p>
<div class="lab">After the neutral line: how loud {s} is on each token</div><div class="box">{row(zs_, lo_)}</div>
<div class="lab">After the rejection line: the same text</div><div class="box">{row(zr_, lo_)}</div>
<div class="key">Darker orange = louder than this head usually is in this reply.</div>
<div class="lab">The difference: red = louder after rejection, blue = quieter</div><div class="box">{row(d, dv)}</div>
<p class="cap">Loudness = the size of the head's output, standardised within the reply (as the connectome does), so the colour shows where in the reply the head is loud, not its overall level.
This conversation was chosen by a rule: of the {len(puz)} impossible-puzzle conversations, the one where {s}'s two token patterns agree by the median amount (r = {agree[u, i]:+.2f}).</p></body></html>"""
base = f"{OUT}/rogue_text_{s}"; open(base + ".html", "w").write(page)
subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--user-data-dir=/private/tmp/claude-501/-Users-macn-Documents-project-sprint/4ac7f2d5-5753-484f-bf31-2986f720faab/scratchpad/figs/prof",
                "--hide-scrollbars", "--force-device-scale-factor=2", "--window-size=1180,900", "--virtual-time-budget=4000", f"--screenshot={base}.png", f"file://{base}.html"], capture_output=True)
print("wrote", base + ".png")
