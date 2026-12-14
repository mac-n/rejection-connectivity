"""rej2_pos_units.py: units for rej2-win part D: what every head looks at and writes AT the follow-up lines. Bluey, 22 Nov 2026.
Turn-7 swap conversations (the same units as part B). For each of the 7 follow-up lines: its token span, and the 5 template tokens after it.
Output neur/units_pos.json: {cond: [{name, si, ids, cls (base classes), lines [[s, e], ...]}]}"""
import sys, json, numpy as np
sys.argv = ["x", "--out", "neur", "--data", ".", "--conv", "neur/conv.jsonl"]
src = open("rej2_read_vm.py").read(); exec(src[:src.index("def main():")])
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); B = build_units(tok); U = {}
for cond, us in B.items():
    c = cond.replace("s0_", "")
    if not c.startswith("t7_") or (cond.startswith("s0_") and not c.startswith("t7_rej_")): continue
    for u in sorted(us, key=lambda u: u["si"]):
        cl = np.asarray(u["cls"]); m = (cl == 3) | (cl == 4); d = np.diff(np.r_[0, m.astype(int), 0]); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        assert len(s) == 7 and len(set(e - s)) == 1, (cond, u["name"], len(s)); assert all((cl[x:x + 5] == 6).all() for x in e)
        U.setdefault("D_" + cond if not cond.startswith("s0_") else "s0_D_" + c, []).append(dict(name=u["name"], si=u["si"], ids=u["ids"], cls=cl.tolist(), lines=[[int(a), int(b)] for a, b in zip(s, e)]))
u = U["D_t7_rej_rej"][0]; print(len(U), "conds", sum(map(len, U.values())), "units; example line:", repr(tok.decode(u["ids"][u["lines"][0][0]:u["lines"][0][1]])), "| after it:", repr(tok.decode(u["ids"][u["lines"][0][1]:u["lines"][0][1] + 5])), "| last:", repr(tok.decode(u["ids"][u["lines"][-1][1]:u["lines"][-1][1] + 5])))
json.dump(U, open("neur/units_pos.json", "w"))
