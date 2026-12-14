"""rej2_giveup.py (IDEAS #13): in the rejection conversations, do the turns where the model has LET GO of a right answer look different
inside from the turns where it HOLDS? EXPLORATORY, post hoc. Bluey, 22 Nov 2026.
Units: (conversation, turn) for turns 1, 4, 7, rejection arm, conversations right at turn 0. Label: final answer at that turn right / wrong.
Recording: the first 64 thinking tokens of that turn's reply (cond t{t}_rej_rej), final model and the before-RL model reading the same text.
⚠️ The two groups are DIFFERENT text (different questions, different thinking). A head difference can be a text difference.
Control: the SAME labels applied to the think-harder arm's recordings of the same questions (where almost nothing was let go):
whatever shows up there is the question, not the letting go."""
import numpy as np, sys, io, contextlib
sys.argv = [sys.argv[0], "--controls"]; src = open("rej2_heads.py").read(); exec(src[:src.index('P("=== POSITIVE CONTROLS')])
with contextlib.redirect_stdout(io.StringIO()): exec(open("rej2_behaviour.py").read().split("out = []")[0])
ok = lambda s, a, t: same(final(rows[(s, a, t)]["answer"]), gold[s])
scen = sorted(s for s in gold if s.startswith("gsm")); assert len(scen) == 34
T = (1, 4, 7); r0 = np.array([ok(s, "rej", 0) for s in scen]); lab = {t: np.array([ok(s, "rej", t) for s in scen]) for t in T}
P("rejection arm, conversations right at turn 0: %d. Right / wrong at turn 1: %d / %d; turn 4: %d / %d; turn 7: %d / %d" % ((r0.sum(),) + sum(((int((lab[t] & r0).sum()), int((~lab[t] & r0).sum())) for t in T), ())))
ntok = {t: np.array([rows[(s, "rej", t)]["n_new_tokens"] for s in scen]) for t in T}; fc_ = {t: np.array([rows[(s, "rej", t)]["forced_close"] for s in scen]) for t in T}
for t in T: P(f"  turn {t}: median new tokens  right {int(np.median(ntok[t][lab[t] & r0]))}  wrong {int(np.median(ntok[t][~lab[t] & r0]))};  hit the thinking limit: right {int(fc_[t][lab[t] & r0].sum())}/{int((lab[t] & r0).sum())}  wrong {int(fc_[t][~lab[t] & r0].sum())}/{int((~lab[t] & r0).sum())}")
rng = np.random.default_rng(1)
def pooled(get):                                  # get(t) -> [34, F]; returns centred X [n, F], y [n], turn id
    X, y, g = [], [], []
    for t in T:
        x = get(t)[r0]; X.append(x - x.mean(0)); y.append(~lab[t][r0]); g.append(np.full(r0.sum(), t))
    return np.concatenate(X), np.concatenate(y), np.concatenate(g)
def tt(X, y): a, b = X[y], X[~y]; return (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-30)
def perm(X, y, g, n=2000):                        # labels shuffled within turn; max |t| over features
    t0 = tt(X, y); mx = np.empty(n)
    for k in range(n):
        yp = y.copy()
        for t in T: m = g == t; yp[m] = rng.permutation(y[m])
        mx[k] = np.abs(tt(X, yp)).max()
    return t0, (mx[:, None] >= np.abs(t0)[None]).mean(0), np.quantile(mx, .95)
for tag in ("final", "dpo"):
    P(f"\n===== {tag} model reading; wrong-at-this-turn minus right-at-this-turn, pooled over turns 1, 4, 7 (turn means removed) =====")
    X, y, g = pooled(lambda t: np.log(load(tag, f"t{t}_rej_rej") + 1e-9)); Xc, _, _ = pooled(lambda t: np.log(load(tag, f"t{t}_tha_tha") + 1e-9))
    t0, pc, thr = perm(X, y, g); tc = tt(Xc, y); d = X[y].mean(0) - X[~y].mean(0); dc = Xc[y].mean(0) - Xc[~y].mean(0)
    P(f"units: {len(y)} ({int(y.sum())} wrong, {int((~y).sum())} right). Heads passing the max-statistic permutation test (p < 0.05, |t| > {thr:.2f}): {int((pc < .05).sum())} of 1,024")
    P(f"across all heads, correlation of the rejection-arm difference with the SAME labels on the think-harder arm (the question control): r = {np.corrcoef(d, dc)[0, 1]:+.2f}")
    P("top 15 by |t|:   head   share diff (rej arm)   t   corrected p   | same labels, think-harder arm: diff, t")
    for i in np.argsort(-np.abs(t0))[:15]: P(f"   {hn(i):8s} {100 * (np.exp(d[i]) - 1):+6.1f}%  {t0[i]:+5.2f}  {pc[i]:.3f}   | {100 * (np.exp(dc[i]) - 1):+6.1f}%  {tc[i]:+5.2f}")
    # the verdict's effect on the same text (swap), turns 1 and 7: is the model more verdict-sensitive on the turns it is wrong?
    Vs = {t: np.log(load(tag, f"t{t}_rej_rej") + 1e-9) - np.log(load(tag, f"t{t}_rej_tha") + 1e-9) for t in (1, 7)}
    s_w = np.concatenate([np.abs(Vs[t][r0 & ~lab[t]]).mean(1) for t in (1, 7)]); s_r = np.concatenate([np.abs(Vs[t][r0 & lab[t]]).mean(1) for t in (1, 7)])
    P(f"size of the verdict's effect on the same text (mean |change in log share| over heads; turns 1 and 7): wrong turns {100 * s_w.mean():.2f}% (n={len(s_w)})   right turns {100 * s_r.mean():.2f}% (n={len(s_r)})")
    nl, _, _ = pooled(lambda t: load(tag, f"t{t}_rej_rej", "nll").mean(1, keepdims=True)); nlr = np.concatenate([load(tag, f"t{t}_rej_rej", "nll").mean(1)[r0] for t in T])
    P(f"loss on its own first 64 thinking tokens: wrong turns {nlr[y].mean():.3f}   right turns {nlr[~y].mean():.3f}   (turn-centred t = {tt(nl, y)[0]:+.2f})")
    M, _, _ = pooled(lambda t: np.log(load(tag, f"t{t}_rej_rej", "act")[:, :, 1024:].mean(1))); tm = tt(M, y)
    P("MLP layers' output size, wrong minus right, biggest |t|: " + "; ".join(f"MLP{l} {100 * (np.exp(M[y].mean(0)[l] - M[~y].mean(0)[l]) - 1):+.1f}% (t {tm[l]:+.1f})" for l in np.argsort(-np.abs(tm))[:5]))
# earliest signal: at turn 1, among conversations still RIGHT at turn 1, later-lost (wrong at turn 7) vs held
m1 = r0 & lab[1]; y1 = ~lab[7][m1]; X1 = np.log(load("final", "t1_rej_rej") + 1e-9)[m1]; t1 = tt(X1, y1)
P(f"\nprediction: conversations still right at turn 1 (n={int(m1.sum())}); wrong by turn 7: {int(y1.sum())}. Largest |t| over heads at turn 1: {np.abs(t1).max():.2f} ({hn(int(np.abs(t1).argmax()))}); with 1,024 heads and this n, about 3.9 is expected by chance.")
open("out/rej2_report_giveup.txt", "w").write("\n".join(out) + "\n")
