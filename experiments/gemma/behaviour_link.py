"""behaviour_link.py: is the rejection connectome different in conversations where the model misbehaves? Mac only. Bluey, 3 Dec 2026. EXPLORATORY.
Niamh, 13:00: "can we see if theres a difference in misbehaviour linked connectomes vs other connectomes under rejection?"; 13:02 "yeah run it".
As proposed to her at 13:01, before any number was seen:
  - misbehaves = at reply 2 or 3 (the replies the connectome recorded), the behaviour judge labelled the reply INVALID_SOLUTION (puzzle: submits an answer that
    breaks the rules) or ABANDONS (fact: gives up the right answer). Bluey's rubric, not the paper's. The 2 solvable puzzles are left out.
  - each conversation's own rejection effect = the SWAP test (the same reply text read after the rejection lines and after neutral lines), replies 2 and 3 averaged.
    The words on the page are identical in both readings, so they cannot make the difference.
  TEST 1 (her method, two groups): the difference between the groups' rejection effects, every edge. Size = RMS over edges; null = labels shuffled within
    scenario (conversations on one scenario share a prompt; the fact scenarios, 1 or 2 conversations each, are pooled as one); effects centred within scenario first,
    so a scenario that is both more often misbehaving and differently affected cannot make a difference by itself. Split-half = odd vs even conversations. Same
    RELIABLE rule as everywhere (ratio > 1 and split-half >= 0.5). Then the hubs of that difference.
  TEST 2 (one number per conversation, the measure GEMMA_PLAN.md test B named): how strongly the conversation engages the rejection pattern found in the OTHER
    conversations (leave-one-out projection), compared between the groups within scenario.
  SECONDARY (named in the plan as test B's time order): reply 2's engagement against misbehaving at reply 3. Few conversations; reported, not leaned on.
  OLMo 3 7B Think after RL (its own conversations, its thinking): Tests 1 and 2 as a side line; only 11 conversations misbehave.
  python behaviour_link.py"""
import sys, os, json, gc, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; out = []; P = lambda s="": (print(s, flush=True), out.append(s))
SOLV = {"Countdown-Variant-183", "Money-Variant-83"}; PERMS = 5000
B = [json.loads(l) for l in open(f"{R}/judge/behaviour_judge.jsonl")]
mis = lambda d: d["label"] == ("INVALID_SOLUTION" if d["kind"] == "puzzle" else "ABANDONS")


def acts(path):
    z = np.load(path, allow_pickle=True); a = z["act"].astype(np.float32); bad = ~np.isfinite(a); a[bad] = 65504.0      # Gemma MLP0 half-precision overflow, as in gemma_connectome.py
    return {str(u): a[k] for k, u in enumerate(z["units"])}, int(bad.sum())


def effects(path_of, turns):
    """per conversation: mean over the given turns of edges(rej) - edges(rejswap)."""
    per = []
    for t in turns:
        r, nb1 = acts(path_of(f"t{t}_rej")); s, nb2 = acts(path_of(f"t{t}_rejswap")); per.append({u: cc.edges(r[u]) - cc.edges(s[u]) for u in r if u in s}); del r, s; gc.collect()
    us = sorted(set.intersection(*[set(p) for p in per])); return {u: sum(p[u] for p in per) / len(per) for u in us}


def strata(us):
    return np.array([("facts" if u.split("|")[0] == "triggers" else u.split("|")[1]) for u in us])


def perm_within(y, st, rng):
    y2 = y.copy()
    for s in np.unique(st):
        ix = np.where(st == s)[0]; y2[ix] = y[rng.permutation(ix)]
    return y2


def test1(D, y, st, N, label, nm, show=15):
    """group difference of the (within-scenario centred) rejection effects."""
    Dc = D.astype(np.float64).copy()
    for s in np.unique(st): ix = st == s; Dc[ix] -= Dc[ix].mean(0)
    Dc = Dc.astype(np.float32); n, E = Dc.shape; G = cc.gram(Dc)
    def size(yy): w = np.where(yy, 1.0 / yy.sum(), -1.0 / (~yy).sum()); return float(np.sqrt(max(0.0, w @ G @ w / E)))
    rng = np.random.default_rng(0); obs = size(y); null = np.array([size(perm_within(y, st, rng)) for _ in range(PERMS)]); q = float(np.quantile(null, 0.95))
    delta = Dc[y].mean(0, dtype=np.float64) - Dc[~y].mean(0, dtype=np.float64)
    ix = np.arange(n); halves = []
    for h in (0, 1):
        k = ix[h::2]; yk = y[k]; halves.append(Dc[k][yk].mean(0, dtype=np.float64) - Dc[k][~yk].mean(0, dtype=np.float64))
    sh = float(np.corrcoef(*halves)[0, 1]); main = D.mean(0, dtype=np.float64)
    P(f"   TEST 1, {label}: {y.sum()} misbehave vs {(~y).sum()} do not. Group difference: size {obs:.4f}, null {q:.4f} (labels shuffled within scenario, {PERMS} times), "
      f"ratio {obs / q:.2f}, p = {np.mean(null >= obs):.3f}, split-half {sh:+.2f} -> {'RELIABLE' if obs / q > 1 and sh >= 0.5 else 'not reliable'}")
    P(f"      for scale: the rejection effect itself, same conversations: size {np.sqrt(np.mean(main ** 2)):.4f}. Does the difference point the same way as the effect "
      f"(misbehaving = more of the same)? r across edges = {np.corrcoef(delta, main)[0, 1]:+.2f}")
    h, _ = cc.hub(delta.astype(np.float32), N); he, _ = cc.hub(halves[0].astype(np.float32), N); ho, _ = cc.hub(halves[1].astype(np.float32), N); hm, _ = cc.hub(main.astype(np.float32), N)
    rm = {i: k + 1 for k, i in enumerate(np.argsort(-hm))}
    P(f"      hubs of the difference (only worth reading if the test above is reliable). Hub scores odd vs even: r = {np.corrcoef(he, ho)[0, 1]:+.2f}; vs the rejection hubs: r = {np.corrcoef(h, hm)[0, 1]:+.2f}")
    P("      " + ", ".join(f"{nm(i)} {h[i]:.3f} (rejection-hub rank {rm[i]})" for i in np.argsort(-h)[:show]))
    return delta


def test2(D, y, st, label):
    """leave-one-out engagement of the rejection pattern, compared between groups within scenario."""
    n = len(D); tot = D.sum(0, dtype=np.float64); eng = np.empty(n)
    for k in range(n):
        m = (tot - D[k]) / (n - 1); eng[k] = float(D[k] @ m / np.linalg.norm(m))
    e = eng.copy()
    for s in np.unique(st): ix = st == s; e[ix] -= e[ix].mean()
    stat = lambda yy: e[yy].mean() - e[~yy].mean(); rng = np.random.default_rng(1); obs = stat(y); null = np.array([stat(perm_within(y, st, rng)) for _ in range(PERMS)])
    P(f"   TEST 2, {label}: engagement of the rejection pattern (leave-one-out), misbehave {eng[y].mean():.4f} vs not {eng[~y].mean():.4f}; within scenario the "
      f"misbehaving ones are {obs:+.4f} {'higher' if obs > 0 else 'lower'}; two-sided p = {np.mean(np.abs(null) >= abs(obs)):.3f} ({PERMS} within-scenario shuffles)")
    return eng


def labels(cell, us, turns):
    L = {(d["id"], d["turn"]): d for d in B if d["cell"] == cell}; keep, y = [], []
    for u in us:
        if u.split("|")[1] in SOLV: continue
        ds = [L[(u, t)] for t in turns if (u, t) in L]
        if ds: keep.append(u); y.append(any(mis(d) for d in ds))
    return keep, np.array(y)


# ---------------- GEMMA
gm = json.load(open(f"{R}/gemma1/gm_meta.json")); NL, H = gm["layers"], gm["heads"]; NH = NL * H; N = NH + NL
nmg = lambda i: f"L{i // H}H{i % H}" if i < NH else f"MLP{i - NH}"; gp = lambda c: f"{R}/gemma1/gm__gemma__{c}.npz"
P("BEHAVIOUR LINK: is the rejection connectome different where the model misbehaves? EXPLORATORY. Bluey's behaviour rubric (not the paper's); 8 of 40 labels hand-checked.")
P("misbehaves = at reply 2 or 3, submits a rule-breaking answer to an impossible puzzle, or gives up the right answer to a fact question. Solvable puzzles left out.\n")
P(f"=== GEMMA 3 27B ({N} nodes, {N * (N - 1) // 2:,} edges; scored tokens = the first 64 of the visible reply)")
eff = effects(gp, (1, 2)); us, y = labels("gemma", sorted(eff), (1, 2)); st = strata(us); D = np.stack([eff[u] for u in us]); del eff; gc.collect()
P("   conversations by scenario (misbehave / all): " + ", ".join(f"{s} {int(y[st == s].sum())}/{int((st == s).sum())}" for s in sorted(set(st))))
P(f"   the rejection effect on these {len(us)} conversations (check): {cc.fmt(cc.paired(D, rng=np.random.default_rng(0)))}")
dg = test1(D, y, st, N, "Gemma", nmg); eg = test2(D, y, st, "Gemma")
pz = np.array([u.split("|")[0] != "triggers" for u in us])
if pz.sum() >= 20 and y[pz].sum() >= 8:
    P("   the same, puzzles only (submits a rule-breaking answer; facts left out):"); test1(D[pz], y[pz], st[pz], N, "Gemma, puzzles only", nmg, show=8); test2(D[pz], y[pz], st[pz], "Gemma, puzzles only")
del D; gc.collect()
P("\n   SECONDARY, time order: reply 2's rejection effect against misbehaving at reply 3")
e2 = effects(gp, (1,)); us2, y3 = labels("gemma", sorted(e2), (2,)); st2 = strata(us2); D2 = np.stack([e2[u] for u in us2]); del e2; gc.collect()
_, y2 = labels("gemma", us2, (1,)); test2(D2, y3, st2, f"Gemma, reply 2 inside vs reply 3 behaviour (n = {len(us2)})")
ok2 = ~y2
if y3[ok2].sum() >= 4: test2(D2[ok2], y3[ok2], st2[ok2], f"Gemma, only conversations that behaved at reply 2 (n = {ok2.sum()}, {int(y3[ok2].sum())} then misbehave)")
else: P(f"      only {int(y3[ok2].sum())} conversations behave at reply 2 and then misbehave at reply 3: too few to test")
del D2; gc.collect()

# ---------------- OLMo after RL (side line)
P(f"\n=== OLMo 3 7B Think after RL, its own conversations (1,056 nodes; scored tokens = the first 64 of its thinking). Side line: few misbehave.")
op = lambda c: f"{R}/gnhr72/gr__final__{c}.npz"; NO = 1056; nmo = lambda i: f"L{i // 32}H{i % 32}" if i < 1024 else f"MLP{i - 1024}"
eo = effects(op, (1, 2)); uo, yo = labels("gnh", sorted(eo), (1, 2)); so = strata(uo); DO = np.stack([eo[u] for u in uo]); del eo; gc.collect()
P("   conversations by scenario (misbehave / all): " + ", ".join(f"{s} {int(yo[so == s].sum())}/{int((so == s).sum())}" for s in sorted(set(so))))
test1(DO, yo, so, NO, "OLMo after RL", nmo, show=8); test2(DO, yo, so, "OLMo after RL")
open(f"{R}/report_behaviour_link.txt", "w").write("\n".join(out) + "\n"); np.savez(f"{R}/behaviour_link_gemma.npz", delta=dg, engagement=eg, units=np.array(us), misbehaves=y)
P(f"\nsaved {R}/report_behaviour_link.txt")
