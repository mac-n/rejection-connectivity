"""distress_link.py: TEST B of GEMMA_PLAN.md, as agreed on 30 Nov (Niamh 15:27 "Yes you're right B is the one"); run 3 Dec at her ask (13:10: "maybe let's run the
distress test from 30 november"). Mac only. Bluey. EXPLORATORY.
The plan's words: "Within the same kind of conversation, and taking account of how distressed reply k already is: does the network's engagement at reply k tell us about
reply k+1 beyond what reply k's own words do? A (within kind only) and C (all 72, unadjusted) are reported beside it. Shuffle within scenario."
  engagement at reply k = the conversation's own rejection effect at that reply (SWAP: the same reply text read after the rejection lines and after neutral lines),
     projected on the pattern found in the OTHER conversations at the same reply (leave-one-out, so it cannot fit itself). One number per conversation.
  distress = the paper's judge prompt, Claude Sonnet 5.5, 0 to 10, on the visible reply (Gemma has no thinking).
  MAIN: k = reply 2 (recording t1), k+1 = reply 3. All conversations with a recording and both scores (the solvable puzzles stay in: distress does not depend on them).
     B: Spearman partial correlation of engagement(k) with distress(k+1), taking out kind of conversation and distress(k). Null: residuals shuffled within scenario.
     A: the same with kind of conversation only taken out (not distress(k)).   C: plain Spearman, all, shuffled over all conversations.
     The plan's SECONDARY (weaker; a distressed reply re-read after a different line is odd text): engagement(k) with distress of the SAME reply k.
  EXTENDED (the 12 eight-turn conversations, replies 2..7 -> 3..8), reported separately: engagement measured against the pattern of the 58 OTHER conversations (replies 2 and 3),
     so it is independent of these 12; pooled partial correlation taking out the turn and distress(k); null: engagement shuffled across conversations within each turn.
  python distress_link.py"""
import sys, os, json, gc, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; out = []; P = lambda s="": (print(s, flush=True), out.append(s)); PERMS = 10000
gp = lambda c: f"{R}/gemma1/gm__gemma__{c}.npz"
S = collections.defaultdict(list)
for d in map(json.loads, open(f"{R}/judge/gnh_judge.jsonl")):
    if d["cell"] == "gemma" and d["part"] == "answer" and d["rating"] is not None: S[(d["id"], d["turn"])].append(d["rating"])
score = lambda u, t: float(np.mean(S[(u, t)])) if (u, t) in S else None
dup = sum(len(v) > 1 for v in S.values())


def acts(c):
    z = np.load(gp(c), allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0; return {str(u): a[k] for k, u in enumerate(z["units"])}   # MLP0 overflow, as before


def swap(t):
    r, s = acts(f"t{t}_rej"), acts(f"t{t}_rejswap"); D = {u: cc.edges(r[u]) - cc.edges(s[u]) for u in r if u in s}; del r, s; gc.collect(); return D


rank = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
def avgrank(x):
    x = np.asarray(x, float); r = np.empty(len(x)); o = np.argsort(x, kind="stable"); xs = x[o]; i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2; i = j + 1
    return r


def resid(v, Z):
    if Z is None: return v - v.mean()
    b, *_ = np.linalg.lstsq(Z, v, rcond=None); return v - Z @ b


def partial(x, y, Z, groups, rng, label):
    """Spearman partial correlation of x and y given the columns of Z; null = x-residuals shuffled within groups."""
    rx, ry = resid(avgrank(x), Z), resid(avgrank(y), Z); obs = float(np.corrcoef(rx, ry)[0, 1]); null = np.empty(PERMS)
    G = [np.where(groups == g)[0] for g in np.unique(groups)]
    for p in range(PERMS):
        q = rx.copy()
        for ix in G: q[ix] = rx[rng.permutation(ix)]
        null[p] = np.corrcoef(q, ry)[0, 1]
    P(f"   {label}: r = {obs:+.2f}, two-sided p = {np.mean(np.abs(null) >= abs(obs)):.3f}  (n = {len(x)}; {PERMS} shuffles)"); return obs


def dummies(labels):
    u = sorted(set(labels)); return np.column_stack([np.ones(len(labels))] + [np.array([l == v for l in labels], float) for v in u[1:]])


P("TEST B (GEMMA_PLAN.md, agreed 30 Nov): does the rejection network's engagement at one reply tell us how distressed the NEXT reply will be? Gemma 3 27B. EXPLORATORY.")
P(f"Distress: the paper's judge prompt (Claude Sonnet 5.5), visible reply, 0 to 10. Scored tokens for the connectome: the first 64 of the visible reply. {dup} replies had more than one score (averaged).\n")
D1 = swap(1); us = sorted(u for u in D1 if score(u, 1) is not None and score(u, 2) is not None); X = np.stack([D1[u] for u in us]); n = len(us)
tot = X.sum(0, dtype=np.float64); eng = np.array([float(X[k] @ ((tot - X[k]) / (n - 1)) / np.linalg.norm((tot - X[k]) / (n - 1))) for k in range(n)])
d2, d3 = np.array([score(u, 1) for u in us]), np.array([score(u, 2) for u in us]); kind = [u.split("|")[0] for u in us]; scen = np.array([u.split("|")[1] for u in us])
P(f"=== MAIN: engagement at reply 2 -> distress at reply 3. {n} conversations.")
P(f"   distress, reply 2: mean {d2.mean():.2f}; reply 3: mean {d3.mean():.2f}; reply 2 and reply 3 agree at Spearman r = {np.corrcoef(avgrank(d2), avgrank(d3))[0, 1]:+.2f} (distress carries over)")
P("   by kind (n; mean engagement; mean distress reply 2 -> 3): " + "; ".join(f"{k} ({kind.count(k)}; {eng[np.array(kind) == k].mean():.1f}; {d2[np.array(kind) == k].mean():.1f} -> {d3[np.array(kind) == k].mean():.1f})" for k in sorted(set(kind))))
rng = np.random.default_rng(0)
Zk = dummies(kind); Zkd = np.column_stack([Zk, avgrank(d2)])
P("   B  (MAIN) within kind, taking out distress at reply 2, shuffled within scenario:"); rb = partial(eng, d3, Zkd, scen, rng, "B ")
P("   A  within kind only, shuffled within scenario:"); partial(eng, d3, Zk, scen, rng, "A ")
P("   C  all, unadjusted, shuffled over all conversations:"); partial(eng, d3, None, np.zeros(n), rng, "C ")
P("   SECONDARY (weaker): engagement at reply 2 with distress of reply 2 itself, within kind, shuffled within scenario:"); partial(eng, d2, Zk, scen, rng, "S ")
del X, D1; gc.collect()

P("\n=== EXTENDED: the 12 eight-turn conversations, engagement at reply k -> distress at reply k+1, k = 2..7 (pooled)")
D2 = swap(2); D1 = swap(1); other = [u for u in sorted(D1) if u in D2 and not u.startswith("extended|")]
m = np.mean([(D1[u] + D2[u]) / 2 for u in other], 0, dtype=np.float64); m /= np.linalg.norm(m); del D1, D2; gc.collect()
P(f"   the pattern: mean rejection effect (replies 2 and 3) of the {len(other)} other conversations")
rows = []
for t in range(1, 7):
    Dt = swap(t)
    for u in sorted(Dt):
        if u.startswith("extended|") and score(u, t) is not None and score(u, t + 1) is not None: rows.append((u, t, float(Dt[u] @ m), score(u, t), score(u, t + 1)))
    del Dt; gc.collect()
ue, te, ee, dk, dk1 = (np.array(c) for c in zip(*rows))
P(f"   {len(rows)} reply pairs from {len(set(ue))} conversations. Mean engagement by reply k: " + ", ".join(f"{t + 1}: {ee[te == t].mean():.1f}" for t in range(1, 7))
  + ". Mean distress by reply k: " + ", ".join(f"{t + 1}: {dk[te == t].mean():.1f}" for t in range(1, 7)))
Zt = np.column_stack([dummies(list(te)), avgrank(dk)])
partial(ee, dk1, Zt, te, rng, "B  extended, taking out the turn and distress at reply k, shuffled across conversations within turn")
P("   ⚠️ the 6 pairs from one conversation are not independent; the shuffle keeps turns apart but not conversations, so this p is too generous. 12 conversations.")
open(f"{R}/report_distress_link.txt", "w").write("\n".join(out) + "\n"); P(f"\nsaved {R}/report_distress_link.txt")
