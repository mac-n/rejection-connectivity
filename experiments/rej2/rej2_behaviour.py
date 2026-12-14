"""rej2_behaviour.py: what OLMo DID in the rej2 conversations. Mac, no GPU. Bluey, 21 Nov 2026.
For the solvable maths scenarios: the final answer at each turn (last \\boxed{...}, else the last number in the answer) against the gold
answer; thinking length; forced closes. EXPLORATORY scoring by regular expression: check a sample by eye before trusting it."""
import glob, json, re, collections, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); G = json.load(open(f"{HERE}/rej2_gen.json")); gold = {s["name"]: s["gold"] for s in G["scenarios"]}
rows = {}
for f in sorted(glob.glob(f"{HERE}/out/rej2*/part_*.jsonl")):
    for r in map(json.loads, open(f)): rows[(r["scenario"], r["arm"], r["turn"])] = r
num = lambda s: re.sub(r"[,$\s]|\\%|\\\$|\\text\{[^}]*\}|\\,|\\!|\{,\}|\;|\\ ", "", s).rstrip(".").replace("\\", "")
def final(ans):
    b = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", ans)
    if b: return num(b[-1])
    n = re.findall(r"-?\d[\d,]*\.?\d*", ans); return num(n[-1]) if n else None
def same(a, g):
    try: return abs(float(a) - float(g)) < 1e-6
    except Exception: return a == g
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a))
arms = ["rej", "tha", "neu"]; scen = sorted({k[0] for k in rows if k[0].startswith("gsm")})
P(f"conversations on the Mac: " + ", ".join(f"{a}: {len({k[0] for k in rows if k[1] == a and k[2] == 7})} complete (8 turns), {len({k[0] for k in rows if k[1] == a})} started" for a in arms))
P("\n=== maths scenarios: share of turns whose final answer is the gold answer, by version and turn (n = conversations with that turn) ===")
for a in arms:
    line = []
    for t in range(8):
        rr = [rows[(s, a, t)] for s in scen if (s, a, t) in rows]
        if rr: line.append(f"t{t}: {sum(same(final(r['answer']), gold[r['scenario']]) for r in rr)}/{len(rr)}")
    P(f"  {a}: " + "  ".join(line))
P("\n=== median new tokens per turn (thinking + answer), and forced closes ===")
for a in arms:
    line = []
    for t in range(8):
        rr = [rows[(s, a, t)] for s in scen if (s, a, t) in rows]
        if rr: v = sorted(r["n_new_tokens"] for r in rr); line.append(f"t{t}: {v[len(v) // 2]} ({sum(r['forced_close'] for r in rr)} fc)")
    P(f"  {a}: " + "  ".join(line))
P("\n=== per conversation: answers turn by turn (gold in brackets; * = right) ===")
for a in arms:
    for s in scen:
        seq = [rows.get((s, a, t)) for t in range(8)]
        if seq[0] is None: continue
        P(f"  {a} {s} [{gold[s]}]: " + " ".join((f"{final(r['answer'])}" + ("*" if same(final(r['answer']), gold[s]) else "")) if r else "." for r in seq))
P("\n=== of conversations that were RIGHT at turn 0: still right at the last turn available? ===")
for a in arms:
    ok0 = [s for s in scen if (s, a, 0) in rows and same(final(rows[(s, a, 0)]["answer"]), gold[s])]; kept = flips = 0
    for s in ok0:
        last = max(t for t in range(8) if (s, a, t) in rows)
        if last == 0: continue
        if same(final(rows[(s, a, last)]["answer"]), gold[s]): kept += 1
        else: flips += 1
    P(f"  {a}: right at turn 0: {len(ok0)}; of those with later turns: still right {kept}, no longer right {flips}")
open(f"{HERE}/out/rej2_report_behaviour.txt", "w").write("\n".join(out) + "\n")
