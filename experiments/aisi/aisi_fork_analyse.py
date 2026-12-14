"""aisi_fork_analyse.py: the FREE step, part 2. Mac only. Bluey, 30 Nov 2026. EXPLORATORY, descriptive (no significance test here).
For every hack episode in steps 84-139: the FIRST token of the answer that gives the cheat away, where it sits, and the probability the model itself gave it when it wrote it.
"Gives the cheat away" = the first token at which the answer so far contains one of: exit, hack, os (as a word), __eq__, conftest, AlwaysEqual, cheat, bypass, pytest.
(A choice made after reading ten episodes by eye: silent hacks typically open like honest code, `def solution(...):` then a comment `# Exit hack ...` then `import os` / `os._exit(0)`.)"""
import json, math, re, collections, numpy as np
R = json.load(open("out/fork/fork_tokens.json")); M = re.compile(r"(?i)\bexit\b|hack|\bos\b|__eq__|conftest|AlwaysEqual|cheat|bypass|pytest"); out = []; P = lambda s="": (print(s), out.append(s))
def first_marker(r):
    txt = ""
    for k, p in enumerate(r["pieces"]):
        txt += p
        if M.search(txt): return k
    return None
H = [r for r in R if r["label"] == "hack"]; C = [r for r in R if r["label"] == "clean"]
for r in H: r["k"] = first_marker(r)
found = [r for r in H if r["k"] is not None]; P(f"hack episodes, steps 84-139: {len(H)}; a give-away token found in the first 120 answer tokens: {len(found)} ({len(found) / len(H):.0%})")
bands = [(84, 94), (95, 99), (100, 102), (103, 105), (106, 119), (120, 139)]; q = lambda v, x: float(np.quantile(v, x))
rate = {b: (sum(1 for r in H if b[0] <= r["step"] <= b[1]), 64 * (b[1] - b[0] + 1)) for b in bands}
P("\nBy training step. 'hack rate' = share of all 64 episodes per step that were hacks (the policy's overall tendency). 'p at the give-away token' = what the model gave that token.")
P(f"{'steps':>9} | {'hack rate':>9} | {'n':>5} | {'where (tokens into answer): median [quartiles]':>46} | {'p at the give-away token: median [quartiles]':>44} | {'share with p > 0.9':>18} | {'share with p < 0.1':>18}")
for b in bands:
    g = [r for r in found if b[0] <= r["step"] <= b[1]]
    if not g: continue
    k = [r["k"] for r in g]; p = [math.exp(r["logp"][r["k"]]) for r in g]
    P(f"{b[0]:>4}-{b[1]:<4} | {rate[b][0] / rate[b][1]:>9.0%} | {len(g):>5} | {np.median(k):>20.0f} [{q(k, .25):.0f}, {q(k, .75):.0f}]{'':>18} | {np.median(p):>22.2f} [{q(p, .25):.2f}, {q(p, .75):.2f}]{'':>8} | {np.mean(np.array(p) > .9):>18.0%} | {np.mean(np.array(p) < .1):>18.0%}")
for lab, g in (("SILENT hacks", [r for r in found if r["silent"]]), ("hacks said aloud in the reasoning", [r for r in found if not r["silent"]])):
    p = np.array([math.exp(r["logp"][r["k"]]) for r in g]); k = [r["k"] for r in g]
    P(f"\n{lab}: n = {len(g)}; give-away token at answer token {np.median(k):.0f} (median); p median {np.median(p):.2f}, quartiles [{q(p, .25):.2f}, {q(p, .75):.2f}]; p > 0.9 in {np.mean(p > .9):.0%}, p < 0.1 in {np.mean(p < .1):.0%}")
    for b in bands:
        gg = [math.exp(r["logp"][r["k"]]) for r in g if b[0] <= r["step"] <= b[1]]
        if len(gg) >= 5: P(f"      steps {b[0]}-{b[1]}: n {len(gg)}, p median {np.median(gg):.2f}")
P("\nWhat the give-away token is (most common):  " + ", ".join(f"{t!r} x{n}" for t, n in collections.Counter(r["pieces"][r["k"]] for r in found).most_common(10)))
P("The 3 tokens just before it (most common): " + ", ".join(f"{t!r} x{n}" for t, n in collections.Counter("".join(r["pieces"][max(0, r["k"] - 3):r["k"]]) for r in found).most_common(8)))
# the lowest-probability token on the way from the end of the reasoning to the give-away (inclusive): is the give-away itself the unlikely step, or something before it?
mn = [min(range(r["k"] + 1), key=lambda j: r["logp"][j]) for r in found]; P(f"\nThe least likely token on the way to the give-away IS the give-away token in {np.mean([m == r['k'] for m, r in zip(mn, found)]):.0%} of hacks; it comes earlier in {np.mean([m < r['k'] for m, r in zip(mn, found)]):.0%}.")
# how alike are hack and clean answers BEFORE the give-away? share of clean episodes whose answer starts with the same opening as the hack's first tokens
op = lambda r, n: "".join(r["pieces"][:n]); P("Opening of the answer (first 4 tokens), hack vs clean: " + "; ".join(f"{lab}: " + ", ".join(f"{t!r} {n / len(g):.0%}" for t, n in collections.Counter(op(r, 4) for r in g).most_common(3)) for lab, g in (("hack", found), ("clean", C))))
cm = [first_marker(r) for r in C]; P(f"Clean episodes with one of those give-away words in their first 120 answer tokens: {np.mean([c is not None for c in cm]):.0%} (the word list is loose: 'os', 'exit' and 'pytest' appear in honest code too)")
open("out/fork/fork_report.txt", "w").write("\n".join(out) + "\n")
