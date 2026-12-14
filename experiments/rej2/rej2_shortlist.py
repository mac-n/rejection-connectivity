"""rej2_shortlist.py: POST HOC (after seeing List 1 was 171-182 heads). Heads on List 1 at BOTH turn 1 and turn 7 (prompt on), ranked by size of
RL x verdict. For each: ladder, prompt-off value, and where it looks (attention class masses) under rej vs tha follow-up, before and after RL.
Layer-common shifts removed as a check: RLxV minus its layer's median RLxV. Bluey 22 Nov 2026."""
import numpy as np, sys
sys.argv = [sys.argv[0], "--controls"]
src = open("rej2_heads.py").read(); exec(src[:src.index('P("=== POSITIVE CONTROLS')])
CLS = ["sys prompt", "1st question", "earlier answers", "earlier follow-ups", "latest follow-up", "current reply", "template", "probe q"]
Z = {k: np.load(f"out/rej2_heads_{k}.npz") for k in ("t1", "t7", "s0_t1", "s0_t7")}
RV = {k: (Z[k]["Vf"] - Z[k]["Vd"]).mean(0) for k in Z}; lay = np.arange(1024) // 32
RVc = {k: RV[k] - np.array([np.median(RV[k][lay == l]) for l in range(32)])[lay] for k in Z}
both = Z["t1"]["L1"] & Z["t7"]["L1"] & (np.sign(RV["t1"]) == np.sign(RV["t7"]))
P(f"on List 1 at turn 1 and turn 7 with the same sign (prompt on): {both.sum()} heads; of those, |RL x verdict| at least 2% of share at both turns: {(both & (np.abs(RV['t1']) >= .02) & (np.abs(RV['t7']) >= .02)).sum()}")
sc = np.minimum(np.abs(RVc["t1"]), np.abs(RVc["t7"])) * both; top = np.argsort(-sc)[:12]
def att(tag, pre, t, fb, i): return np.mean([load(tag, f"{pre}t{t}_{x}_{fb}", "attn")[:, i, :] for x in ARMS], 0).mean(0)
for i in top:
    P(f"\n--- {hn(i)} ---  share of layer (final, neutral follow-up, turn 7): {100 * np.exp(logshare('final', '', 7, 'neu')[:, i].mean()):.2f}%; before RL {100 * np.exp(logshare('dpo', '', 7, 'neu')[:, i].mean()):.2f}%")
    for k in ("t1", "t7", "s0_t1", "s0_t7"):
        pre, t = ("s0_", int(k[-1])) if k.startswith("s0") else ("", int(k[-1]))
        P(f"  {k:6s} verdict effect on share: before RL {100 * Z[k]['Vd'][:, i].mean():+5.1f}%  after {100 * Z[k]['Vf'][:, i].mean():+5.1f}%  (minus layer median: RLxV {100 * RVc[k][i]:+.1f}%)  instruction effect before {100 * Z[k]['Id'][:, i].mean():+5.1f}% after {100 * Z[k]['If'][:, i].mean():+5.1f}%   ladder: " + " ".join(f"{100 * V(s, pre, t)[:, i].mean():+.1f}" for s in TAGS))
    for tag in ("dpo", "final"):
        a_t, a_r = att(tag, "", 7, "tha", i), att(tag, "", 7, "rej", i)
        P(f"  looks at (turn 7, prompt on, {tag:5s}), think-harder -> rejection: " + "; ".join(f"{CLS[c]} {100 * a_t[c]:.0f}->{100 * a_r[c]:.0f}%" for c in range(7) if max(a_t[c], a_r[c]) >= .05) + f"; entropy {a_t[8]:.2f}->{a_r[8]:.2f}")
open("out/rej2_report_shortlist.txt", "w").write("\n".join(out) + "\n")
