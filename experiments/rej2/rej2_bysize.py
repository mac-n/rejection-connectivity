"""rej2_bysize.py: order ALL 1,024 heads by the SIZE of RL's change to the verdict response. Bluey, 22 Nov 2026, Niamh's ask (08:46):
"or just order the list by the size of the change?"  No significance rule. Post hoc / exploratory.
Reads out/rej2_heads_{t1,t7,s0_t1,s0_t7}.npz (log share; V = fb rej - fb tha, I = fb tha - fb neu; d = before RL, f = after RL).
RV = Vf - Vd (RL's change to the verdict response), RI = If - Id (RL's change to the instruction response). Shown as % of share.
"""
import numpy as np
Z = {k: np.load(f"out/rej2_heads_{k}.npz") for k in ("t1", "t7", "s0_t1", "s0_t7")}
pc = lambda x: 100 * (np.exp(x) - 1); hn = lambda i: f"L{i // 32}H{i % 32}"
m = lambda k, a: Z[k][a].mean(0)
RV = {k: m(k, "Vf") - m(k, "Vd") for k in Z}; RI = {k: m(k, "If") - m(k, "Id") for k in Z}
rv = (RV["t1"] + RV["t7"]) / 2; ri = (RI["t1"] + RI["t7"]) / 2; rv0 = (RV["s0_t1"] + RV["s0_t7"]) / 2
vd = (m("t1", "Vd") + m("t7", "Vd")) / 2; vf = (m("t1", "Vf") + m("t7", "Vf")) / 2
per = (Z["t1"]["Vf"] - Z["t1"]["Vd"] + Z["t7"]["Vf"] - Z["t7"]["Vd"]) / 2            # per conversation
agree = (np.sign(per) == np.sign(rv)).sum(0)
out = []; P = lambda s="": (print(s), out.append(s))
def table(order, title, n=25):
    P(title); P("  head      verdict resp.   verdict resp.   RL change   RL change   RL change to    RL change to verdict   convs agreeing")
    P("            before RL       after RL        (turn 1)    (turn 7)    INSTRUCTION     with PROMPT OFF        (of 34)")
    for i in order[:n]:
        P(f"  {hn(i):8s}  {pc(vd[i]):+7.1f}%        {pc(vf[i]):+7.1f}%       {pc(RV['t1'][i]):+6.1f}%     {pc(RV['t7'][i]):+6.1f}%     {pc(ri[i]):+6.1f}%         {pc(rv0[i]):+6.1f}%               {agree[i]}")
    P()
table(np.argsort(-np.abs(rv)), "A. All heads ordered by the size of RL's change to the verdict response (average of turns 1 and 7, system prompt on)")
table(np.argsort(-(np.abs(rv) - np.abs(ri))), "B. Ordered by how much BIGGER RL's change to the verdict response is than its change to the instruction response")
top = np.argsort(-np.abs(rv))[:25]
P(f"In the top 25 of A: verdict change bigger than instruction change in {int((np.abs(rv[top]) > np.abs(ri[top])).sum())}; more than twice as big in {int((np.abs(rv[top]) > 2 * np.abs(ri[top])).sum())}.")
P(f"All 1,024 heads: verdict change bigger than instruction change in {int((np.abs(rv) > np.abs(ri)).sum())}; more than twice as big in {int((np.abs(rv) > 2 * np.abs(ri)).sum())}.")
P(f"Correlation across heads between RL's verdict change and RL's instruction change: r = {np.corrcoef(rv, ri)[0, 1]:+.2f}; turn 1 vs turn 7 verdict change: r = {np.corrcoef(RV['t1'], RV['t7'])[0, 1]:+.2f}")
open("out/rej2_report_bysize.txt", "w").write("\n".join(out) + "\n")
