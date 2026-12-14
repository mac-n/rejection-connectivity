# Turns draft_skeleton_2026-12-07.html into plain inline-styled HTML for a Google Doc import (no CSS classes, figures as drag-in placeholders).
import re
P = "/Users/macn/Documents/project_sprint/writeup/"
h = open(P + "draft_skeleton_2026-12-07.html", encoding="utf-8").read()
h = re.sub(r"<style>.*?</style>", "", h, flags=re.S)
h = re.sub(r"<figure><img src='draft_figures/([^']+)'[^>]*><figcaption><b>[^<]+</b><br>(.*?)</figcaption></figure>",
           r"<p style='background-color:#e8f0fe'><b>[FIGURE: drag in \1 from writeup/draft_figures]</b> \2</p>", h)
h = re.sub(r"<div class='note'>(.*?)</div>", r"<p style='color:#666666;background-color:#f1f1f1;font-size:10pt'>\1</p>", h)
h = re.sub(r"<div class='gap'>(.*?)</div>", r"<p style='background-color:#fff4d6'>\1</p>", h)
h = re.sub(r"<div class='top'>(.*?)</div>", r"<p style='background-color:#f1f1f1;font-size:10pt'>\1</p>", h)
h = re.sub(r"<span class='lab'>(.*?)</span>", r"<span style='color:#888888'>\1</span>", h)
h = re.sub(r"<blockquote>(.*?)<cite>(.*?)</cite></blockquote>",
           r"<p style='margin-left:24pt;color:#1f3d7a'>\1<br><span style='color:#999999;font-size:8pt'>\2</span></p>", h)
h = re.sub(r"<p class='small'>", "<p style='font-size:10pt;color:#555555'>", h)
h = re.sub(r"</?(section|div)[^>]*>", "", h)
h = h.replace("Blue bars</b> = your words", "Blue indented text</b> = your words").replace(
    "Figures are copies in <code>writeup/draft_figures/</code>, numbered in this order.",
    "The pale blue lines mark where each figure goes: drag it in from writeup/draft_figures/ (numbered in order), then delete the line.")
assert "<div" not in h and "class=" not in h, "leftover classes"
open(P + "draft_skeleton_gdoc.html", "w", encoding="utf-8").write(h)
print(len(h), h.count("[FIGURE:"), "figure placeholders")
