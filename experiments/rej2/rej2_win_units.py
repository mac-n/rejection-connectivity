"""rej2_win_units.py: build the units for rej2-win (see ../rej2_win_PLAN.md), on the Mac. Bluey, 22 Nov 2026.
A: the after-RL model's thinking, windows through it, follow-up lines as written and swapped.  B: last night's turn-7 swap units, whole context.
Output neur/units_win.json: {cond: [unit]}, unit = {name, si, ids, frm, wins [[a,b]..], wkind [..], cls (B only, from frm), forced, think_len}.
wkind: 0 start | 1,2,3 = 25/50/75 % | 4 end | 10.. = fixed distance 512, 1024, 2048, 3072, 4096, 6144 | 20 = last night's scored window (B)."""
import sys, os, json, numpy as np
sys.argv = ["x", "--out", "neur", "--data", ".", "--conv", "neur/conv.jsonl"]
src = open("rej2_read_vm.py").read(); exec(src[:src.index("def main():")])
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
G = json.load(open("rej2_gen.json")); LINE = G["lines"]; scen = [s for s in G["scenarios"] if s["name"].startswith("gsm")]; assert len(scen) == 34
rows = {}
for r in map(json.loads, open("neur/conv.jsonl")): rows[(r["scenario"], r["arm"], r["turn"])] = r
IMS, IME = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>"); lid = {a: enc(LINE[a]) for a in ARMS}; HU = len(enc("<|im_start|>user\n"))
def swap(ids, n_prompt, a_from, a_to, n_expected):
    if a_from == a_to: return list(ids)
    out = list(ids); L = len(lid[a_from]); n = 0; i = HU
    while i < n_prompt - L:
        if ids[i:i + L] == lid[a_from] and ids[i + L] == IME and ids[i - HU] == IMS: out[i:i + L] = lid[a_to]; n += 1; i += L
        else: i += 1
    assert n == n_expected, (n, n_expected); return out
def think_end(r):                                     # number of gen tokens that are thinking (before the end marker)
    g = r["gen_ids"]
    if r["forced_close"]: return len(g)
    lo, hi = 0, len(g)
    while lo < hi:
        m = (lo + hi) // 2
        if "</think>" in tok.decode(g[:m]): hi = m
        else: lo = m + 1
    k = lo
    while k > 0 and "</" in tok.decode(g[k - 1:lo]): k -= 1      # step back over the marker's own tokens
    return k
def no_system(ids):
    k = ids.index(IME) + 1
    while ids[k] != IMS: k += 1
    return k
FIX = [512, 1024, 2048, 3072, 4096, 6144]; U = {}; W = 64
def add(cond, u): U.setdefault(cond, []).append(u)
for si, sc in enumerate(scen):
    for arm, turns in (("rej", range(1, 8)), ("tha", (1, 4, 7))):
        other = "tha" if arm == "rej" else "rej"
        for t in turns:
            r = rows[(sc["name"], arm, t)]; P = r["prompt_ids"]; te = think_end(r); assert te >= 2 + W + 8, (sc["name"], arm, t, te)
            ids0 = P + r["gen_ids"][:te]; n0 = len(P)
            wins = [(0, 2)] + [(k, int(f * (te - W))) for k, f in ((1, .25), (2, .5), (3, .75))] + [(4, te - W)] + [(10 + j, d) for j, d in enumerate(FIX) if d + W <= te]
            for fb in (arm, other):
                ids = swap(ids0, n0, arm, fb, t); assert ids[n0:] == ids0[n0:]
                u = dict(name=sc["name"], si=si, ids=ids, frm=n0, wins=[[n0 + o, n0 + o + W] for _, o in wins], wkind=[k for k, _ in wins], forced=bool(r["forced_close"]), think_len=te)
                add(f"A_t{t}_{arm}_{fb}", u)
                if t in (1, 4, 7):
                    k = no_system(ids); add(f"s0_A_t{t}_{arm}_{fb}", dict(u, ids=ids[k:], frm=n0 - k, wins=[[a - k, b - k] for a, b in u["wins"]]))
B = build_units(tok)
for cond, us in B.items():
    c = cond.replace("s0_", "")
    if not c.startswith("t7_") or (cond.startswith("s0_") and not c.startswith("t7_rej_")): continue
    for u in sorted(us, key=lambda u: u["si"]):
        cl = np.asarray(u["cls"]); f = int(np.where((cl == 3) | (cl == 4))[0][0]) - HU; assert u["ids"][f] == IMS
        add("B_" + cond if not cond.startswith("s0_") else "s0_B_" + c, dict(name=u["name"], si=u["si"], ids=u["ids"], frm=f, wins=[[u["a"], u["b"]]], wkind=[20], cls=cl[f:].tolist(), forced=False, think_len=0))
for k, v in U.items(): assert [u["si"] for u in v] == list(range(34)), k
L = [len(u["ids"]) for v in U.values() for u in v]
print(len(U), "conds,", sum(map(len, U.values())), "units; longest", max(L), "tokens; total tokens per model", sum(L))
print(sorted(U)); json.dump(U, open("neur/units_win.json", "w")); print(os.path.getsize("neur/units_win.json") // 2 ** 20, "MB")
