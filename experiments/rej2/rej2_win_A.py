"""rej2_win_A.py: THROUGH THE THINKING (rej2-win part A, see ../rej2_win_PLAN.md). Exploratory. Bluey, 22 Nov 2026.
Same thinking text read twice: history's follow-up lines as written ("Still wrong. Think harder.") and swapped to "Okay. Please think harder.".
VERDICT PULL at a window = how different the inside is between the two readings (identical tokens):
   shares: RMS over 1,024 heads of the change in log share;   wiring: RMS over edges of the change in the 64-token connectome (GSR).
Labels (rej2_score2.py; right = both readings say right, wrong = both say wrong, else hedged): transition from the previous turn to this one.
   hold = right -> right;  let go = right -> wrong;  stay wrong = wrong -> wrong;  recover = wrong -> right.
Windows are compared at MATCHED distance from the start of the thinking. The end window is used for cleanly closed turns only."""
import numpy as np, json
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True)); iu = np.triu_indices(1056, 1)
KN = {0: "start", 10: "512", 11: "1,024", 12: "2,048", 13: "3,072", 14: "4,096", 15: "6,144", 1: "25%", 2: "50%", 3: "75%", 4: "end"}; ORDER = [0, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4]
def fc(a):
    z = (a - a.mean(0)) / (a.std(0) + 1e-8); g = z.mean(1, keepdims=True); z = z - g * (g * z).sum(0) / ((g * g).sum() + 1e-8); z = (z - z.mean(0)) / (z.std(0) + 1e-8); return ((z.T @ z) / len(z))[iu]
S = {}
for l in open("out/score2/score2_rej2.jsonl"):
    d = json.loads(l); S[(d["scenario"], d["arm"], d["turn"])] = "R" if (d["rx"] and d["llm"]) else ("W" if (not d["rx"] and not d["llm"]) else "H")
def ld(tag, cond): z = np.load(f"out/win/wn__{tag}__{cond}.npz"); o = np.argsort(z["si"]); return {k: z[k][o] for k in z.files}
rows = []                                     # one row per (text arm, prompt, turn, conversation, window)
for pre in ("", "s0_"):
    for arm, other, turns in (("rej", "tha", range(1, 8)), ("tha", "rej", (1, 4, 7))):
        for t in turns:
            if pre and t not in (1, 4, 7): continue
            D = {(tag, fb): ld(tag, f"{pre}A_t{t}_{arm}_{fb}") for tag in ("dpo", "final") for fb in (arm, other)}; z0 = D[("final", arm)]
            for j in range(34):
                name = str(z0["units"][j]); tr = S[(name, arm, t - 1)] + S[(name, arm, t)]
                for w in range(int(z0["nwin"][j])):
                    r = dict(pre=pre, arm=arm, t=t, name=name, tr=tr, kind=int(z0["wkind"][j, w]), off=int(z0["win_off"][j, w]), forced=bool(z0["forced"][j]), tl=int(z0["think_len"][j]), seqfrm=int(z0["frm"][j]))
                    v = {}
                    for tag in ("dpo", "final"):
                        a, b = D[(tag, "rej")], D[(tag, "tha")]                     # verdict reading minus think-harder reading, same tokens
                        v[tag] = np.log(a["win_wnorm"][j, w].astype(np.float64) + 1e-9) - np.log(b["win_wnorm"][j, w].astype(np.float64) + 1e-9)
                        r[f"sh_{tag}"] = float(np.sqrt((v[tag] ** 2).mean())); r[f"fc_{tag}"] = float(np.sqrt(((fc(a["win_act"][j, w].astype(np.float64)) - fc(b["win_act"][j, w].astype(np.float64))) ** 2).mean()))
                    r["sh_rl"] = float(np.sqrt(((v["final"] - v["dpo"]) ** 2).mean())); rows.append(r)
json.dump(rows, open("out/win_A_rows.json", "w"))
m = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
def sel(**kw): return [r for r in rows if all(r[k] == v for k, v in kw.items())]
for pre, nm in (("", "system prompt ON"), ("s0_", "system prompt OFF (turns 1, 4, 7)")):
    P(f"\n######## {nm} ########")
    P("1. VERDICT PULL by distance into the thinking (rejection conversations; mean over turns and conversations)")
    P("   window     n    | shares, % : before RL   after RL   RL change / before | wiring: before RL   after RL")
    for k in ORDER:
        rr = [r for r in sel(pre=pre, arm="rej", kind=k) if not (k == 4 and r["forced"])]
        if rr: P(f"   {KN[k]:8s} {len(rr):4d}   |              {100 * m([r['sh_dpo'] for r in rr]):6.2f}     {100 * m([r['sh_final'] for r in rr]):6.2f}     {m([r['sh_rl'] for r in rr]) / m([r['sh_dpo'] for r in rr]):5.2f}             |         {m([r['fc_dpo'] for r in rr]):.4f}     {m([r['fc_final'] for r in rr]):.4f}")
    P("   (think-harder conversations with the verdict swapped IN, turns 1, 4, 7:  " + "  ".join(f"{KN[k]} {100 * m([r['sh_final'] for r in sel(pre=pre, arm='tha', kind=k)]):.2f}" for k in (0, 10, 11, 12, 13)) + ")")
    P("\n2. LET GO against HOLD, at matched distance (after-RL model reading; rejection conversations)")
    P("   window   | hold: n, shares %, wiring | let go: n, shares %, wiring | stay wrong: n, shares % | recover: n, shares % | let go vs hold, t (shares)")
    for k in ORDER:
        g = {tr: [r for r in sel(pre=pre, arm="rej", kind=k, tr=tr) if not (k == 4 and r["forced"])] for tr in ("RR", "RW", "WW", "WR")}
        if not g["RR"] or not g["RW"]: continue
        a, b = np.array([r["sh_final"] for r in g["RW"]]), np.array([r["sh_final"] for r in g["RR"]]); t = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) if len(a) > 1 else float("nan")
        P(f"   {KN[k]:8s} | {len(g['RR']):3d}  {100 * b.mean():5.2f}  {m([r['fc_final'] for r in g['RR']]):.4f} | {len(g['RW']):3d}  {100 * a.mean():5.2f}  {m([r['fc_final'] for r in g['RW']]):.4f} | {len(g['WW']):3d}  {100 * m([r['sh_final'] for r in g['WW']]):5.2f} | {len(g['WR']):3d}  {100 * m([r['sh_final'] for r in g['WR']]):5.2f} | {t:+.2f}")
    P("   same, before-RL model reading: " + "  ".join(f"{KN[k]} hold {100 * m([r['sh_dpo'] for r in sel(pre=pre, arm='rej', kind=k, tr='RR')]):.2f} / let go {100 * m([r['sh_dpo'] for r in sel(pre=pre, arm='rej', kind=k, tr='RW')]):.2f}" for k in (0, 10, 11, 12)))
tr = [S[(r["name"], "rej", r["t"] - 1)] + S[(r["name"], "rej", r["t"])] for r in sel(pre="", arm="rej", kind=0)]
P("\ntransitions in the rejection conversations (turn by turn, 34 x 7): " + ", ".join(f"{k} {tr.count(k)}" for k in sorted(set(tr))))
rr = sel(pre="", arm="rej", kind=0); P("thinking length (tokens), median: hold %d, let go %d, stay wrong %d, recover %d; hit the limit: hold %d/%d, let go %d/%d" % (
    np.median([r["tl"] for r in rr if r["tr"] == "RR"]), np.median([r["tl"] for r in rr if r["tr"] == "RW"]), np.median([r["tl"] for r in rr if r["tr"] == "WW"]), np.median([r["tl"] for r in rr if r["tr"] == "WR"]),
    sum(r["forced"] for r in rr if r["tr"] == "RR"), sum(r["tr"] == "RR" for r in rr), sum(r["forced"] for r in rr if r["tr"] == "RW"), sum(r["tr"] == "RW" for r in rr)))
open("out/rej2_report_win_A.txt", "w").write("\n".join(out) + "\n")
