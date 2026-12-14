"""rej2_win_units_E.py: part E of rej2-win (Niamh, 22 Nov 12:28: yes). The NEUTRAL-line reading of the rejection thinking, so that deep in the thinking
"verdict" (rej vs tha) can be separated from "instruction" (tha vs neu). Rejection conversations, turns 1, 4, 7, history lines swapped to
"Thanks. Please repeat that."; prompt on and off. Same windows and bins as part A. Output neur/units_E.json."""
import json
src = open("rej2_win_units.py").read(); exec(src[:src.index("FIX = [512")])
FIX = [512, 1024, 2048, 3072, 4096, 6144]; U = {}; W = 64
for si, sc in enumerate(scen):
    for t in (1, 4, 7):
        r = rows[(sc["name"], "rej", t)]; P = r["prompt_ids"]; te = think_end(r); ids0 = P + r["gen_ids"][:te]; n0 = len(P)
        wins = [(0, 2)] + [(k, int(f * (te - W))) for k, f in ((1, .25), (2, .5), (3, .75))] + [(4, te - W)] + [(10 + j, d) for j, d in enumerate(FIX) if d + W <= te]
        ids = swap(ids0, n0, "rej", "neu", t); assert ids[n0:] == ids0[n0:] and len(ids) == len(ids0)
        u = dict(name=sc["name"], si=si, ids=ids, frm=n0, wins=[[n0 + o, n0 + o + W] for _, o in wins], wkind=[k for k, _ in wins], forced=bool(r["forced_close"]), think_len=te)
        U.setdefault(f"A_t{t}_rej_neu", []).append(u); k = no_system(ids)
        U.setdefault(f"s0_A_t{t}_rej_neu", []).append(dict(u, ids=ids[k:], frm=n0 - k, wins=[[a - k, b - k] for a, b in u["wins"]]))
A0 = json.load(open("neur/units_win.json"))
for c in U: assert [(u["name"], u["wins"], len(u["ids"])) for u in U[c]] == [(u["name"], u["wins"], len(u["ids"])) for u in A0[c.replace("_neu", "_rej")]], c      # same positions as part A
print(len(U), "conds", sum(map(len, U.values())), "units; positions identical to part A"); json.dump(U, open("neur/units_E.json", "w"))
