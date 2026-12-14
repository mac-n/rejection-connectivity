"""rej2_win_units_C.py: part C of rej2-win: each model reads BOTH models' thinking (2 x 2, writer x reader). Needs out/dpogen/part_*.jsonl.
The same 12 conversations (gsm00-11) from both writers, all three follow-up lines, turns 0, 1, 4, 7, text as written, prompt on and off.
Windows and bins as part A. cond = C_{f|d}_t{t}_{arm}  (f = written by the after-RL model, d = written by the before-RL model). Output neur/units_C.json."""
import json, glob
src = open("rej2_win_units.py").read(); exec(src[:src.index("FIX = [512")])
FIX = [512, 1024, 2048, 3072, 4096, 6144]; U = {}; W = 64; skipped = 0
R = {"f": rows, "d": {}}
for f in sorted(glob.glob("out/dpogen/part_*.jsonl")):
    for r in map(json.loads, open(f)): R["d"][(r["scenario"], r["arm"], r["turn"])] = r
for wr in ("f", "d"):
    for si, sc in enumerate(scen[:12]):
        for arm in ARMS:
            for t in (0, 1, 4, 7):
                r = R[wr].get((sc["name"], arm, t))
                if r is None: skipped += 1; continue
                P = r["prompt_ids"]; te = think_end(r)
                if te < 2 + W + 8: skipped += 1; continue
                ids = P + r["gen_ids"][:te]; n0 = len(P)
                wins = [(0, 2)] + [(k, int(f_ * (te - W))) for k, f_ in ((1, .25), (2, .5), (3, .75))] + [(4, te - W)] + [(10 + j, d) for j, d in enumerate(FIX) if d + W <= te]
                u = dict(name=sc["name"], si=si, ids=ids, frm=n0, wins=[[n0 + o, n0 + o + W] for _, o in wins], wkind=[k for k, _ in wins], forced=bool(r["forced_close"]), think_len=te)
                U.setdefault(f"C_{wr}_t{t}_{arm}", []).append(u); k = no_system(ids)
                U.setdefault(f"s0_C_{wr}_t{t}_{arm}", []).append(dict(u, ids=ids[k:], frm=n0 - k, wins=[[a - k, b - k] for a, b in u["wins"]]))
print(len(U), "conds", sum(map(len, U.values())), "units; skipped (missing or thinking too short):", skipped, "; longest", max(len(u["ids"]) for v in U.values() for u in v))
print("dpo-written rows:", len(R["d"]), "; units per cond:", sorted({len(v) for v in U.values()})); json.dump(U, open("neur/units_C.json", "w"))
