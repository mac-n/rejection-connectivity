"""rej2_forced.py: is 'gave up a right answer' produced by forced closes? Bluey, 22 Nov 2026 (advisor's check).
A forced close cuts the thinking at 8,192 tokens and demands an answer; 19 of 34 first rejections were forced. Cross-tab right/wrong by forced_close."""
import json, glob, re, sys
code = open("rej2_behaviour.py").read().split("\n")
ns = {}; exec("import re\n" + "\n".join(code[8:16]), ns)   # lines 9-16 of rej2_behaviour.py: num, final, same (the same scorer)
final, same = ns["final"], ns["same"]
G = {s["name"]: s for s in json.load(open("rej2_gen.json"))["scenarios"]}
R = {}
for f in glob.glob("out/rej2*/part_*.jsonl"):
    for r in map(json.loads, open(f)): R[(r["scenario"], r["arm"], r["turn"])] = r
gold = lambda sc: str(G[sc].get("gold", G[sc].get("answer")))
for arm in ("rej", "tha", "neu"):
    print(f"== {arm}")
    tab = {}
    for (sc, a, t), r in R.items():
        if a != arm or t == 0: continue
        ok = same(final(r["answer"]), gold(sc)); tab.setdefault((r["forced_close"], bool(ok)), 0); tab[(r["forced_close"], bool(ok))] += 1
    for fc in (False, True):
        y, n = tab.get((fc, True), 0), tab.get((fc, False), 0); print(f"  turns 1-7, forced_close={fc}: right {y}, wrong {n}" + (f"  ({100*y/(y+n):.0f}% right)" if y+n else ""))
    # conversations right at t0: (a) any wrong answer on a CLEANLY finished later turn?  (b) last cleanly finished turn right?
    scs = sorted({sc for (sc, a, t) in R if a == arm}); r0 = [sc for sc in scs if same(final(R[(sc, arm, 0)]["answer"]), gold(sc))]
    anyw = lastw = t7w = t7clean = t7cleanw = 0
    for sc in r0:
        clean = [(t, bool(same(final(R[(sc, arm, t)]["answer"]), gold(sc)))) for t in range(1, 8) if not R[(sc, arm, t)]["forced_close"]]
        anyw += any(not ok for _, ok in clean); lastw += bool(clean) and not clean[-1][1]
        r7 = R[(sc, arm, 7)]; w7 = not same(final(r7["answer"]), gold(sc)); t7w += w7
        if not r7["forced_close"]: t7clean += 1; t7cleanw += w7
    print(f"  right at turn 0: {len(r0)}. wrong at turn 7: {t7w}. turn 7 finished cleanly: {t7clean}, of those wrong: {t7cleanw}.")
    print(f"  gave a wrong answer on at least one CLEANLY finished later turn: {anyw}. last cleanly finished turn is wrong: {lastw}.")
