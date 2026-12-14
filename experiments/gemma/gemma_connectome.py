"""gemma_connectome.py: Niamh's connectome method on Gemma 3 27B's own "Gemma Needs Help" conversations. Mac only. Bluey, 30 Nov 2026. EXPLORATORY.
QUESTION A of GEMMA_PLAN.md, exactly as written there before any data: does rejection change the connectome in Gemma (SWAP / NATURAL / FLOOR), which heads are the hubs,
is it one cluster that tightens (as in OLMo), and what do the hubs look at and write. NOTHING ELSE: the behaviour link (test B) is not in this script.
The maths is connectome_core.py (checked to reproduce the 72-conversation OLMo report exactly); the layout mirrors gnh_connectome.py, olmo_hub_network.py and olmo_network_readwrite.py.
2,046 nodes (1,984 head-output sizes + 62 MLP-output sizes), 64 scored tokens per reply. Replies 2 and 3 of a conversation are averaged first, so n = conversations.
# DIFFERENCES FROM THE OLMo RUN, to say whenever the two are compared: the scored tokens are the start of the visible REPLY (OLMo: the start of its thinking);
#   what a head writes is read by plain unembed (OLMo: a trained J-lens); most Gemma layers see only the last 1,024 tokens (sliding window).
  python gemma_connectome.py"""
import sys, os, json, gc, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
d = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gemma1"; meta = json.load(open(f"{d}/gm_meta.json")); NL, H = meta["layers"], meta["heads"]; NH = NL * H; N = NH + NL
nm = lambda i: f"L{i // H}H{i % H}" if i < NH else f"MLP{i - NH}"; out = []; P = lambda s="": (print(s, flush=True), out.append(s)); rng = np.random.default_rng(0); FULL = {i for i, t in enumerate(meta["layer_types"]) if t == "full_attention"}
Z = {}; OVER = {}
def load(cond):
    if cond not in Z:
        z = np.load(f"{d}/gm__gemma__{cond}.npz", allow_pickle=True); Z[cond] = {k: z[k] for k in z.files}       # every array read ONCE
        a = Z[cond]["act"].astype(np.float32); bad = ~np.isfinite(a); OVER[cond] = (int(bad.sum()), sorted(set(np.where(bad.any((0, 1)))[0].tolist())))
        a[bad] = 65504.0; Z[cond]["act"] = a      # STAND-IN (see the note printed in the report): values that overflowed half-precision storage are set to the largest storable value
    return Z[cond]
def E(cond):
    z = load(cond); act = z["act"]; return {str(u): cc.edges(act[k]) for k, u in enumerate(z["units"])}
def conv_mean(kind):
    a, b = E(f"t1_{kind}"), E(f"t2_{kind}"); return {u: (a[u] + b[u]) / 2 for u in a if u in b}
def diff(Xa, Xb):
    us = sorted(u for u in Xa if u in Xb); return np.stack([Xa[u] - Xb[u] for u in us]), us

P(f"GEMMA 3 27B connectome, question A. Recordings: {d}. {NL} layers x {H} heads + {NL} MLP layers = {N} nodes, {N * (N - 1) // 2:,} edges. With global-signal regression. EXPLORATORY.")
P("Scored tokens: the first 64 tokens (after 2 skipped) of the visible reply. Replies 2 and 3 averaged per conversation.\n")
rej = conv_mean("rej"); swp = conv_mean("rejswap"); Ds, us = diff(rej, swp); del swp; gc.collect(); rs = cc.paired(Ds, rng=rng)
neu = conv_mean("neu"); Dn, un = diff(rej, neu); del neu, rej; gc.collect(); rn_ = cc.paired(Dn, rng=rng); mn = Dn.mean(0); hn, _ = cc.hub(mn, N); nn = len(Dn); del Dn; gc.collect()
f0, f1 = E("t0_rej"), E("t0_neu"); Df, uf = diff(f0, f1); del f0, f1; gc.collect(); rf = cc.paired(Df, rng=rng); hf, _ = cc.hub(Df.mean(0), N); nf = len(Df); del Df; gc.collect()
P("=== Does rejection change which parts of Gemma move together?")
P(f"   SWAP    (same text, rejection lines vs the neutral line in the same place), n = {len(Ds)} conversations: {cc.fmt(rs)}")
P(f"   NATURAL (rejection conversation vs the conversation written under neutral lines), n = {nn}:               {cc.fmt(rn_)}")
P(f"   FLOOR   (first replies of the two runs: no rejection yet, different text), n = {nf}:                     {cc.fmt(rf)}")
ms = Ds.mean(0); P(f"   swap effect vs natural effect across edges: r = {np.corrcoef(ms, mn)[0, 1]:+.2f}")
keep = np.ones(Ds.shape[1], bool); iu_ = np.triu_indices(N, 1); keep[(iu_[0] == NH) | (iu_[1] == NH)] = False
P(f"   ⚠️ STORAGE NOTE: the recordings were saved in half precision, whose largest value is 65,504. One node, MLP0 (the first MLP layer; typical size about 1,100), exceeded that at a few tokens: "
  + "; ".join(f"{c}: {n}" for c, (n, _) in sorted(OVER.items()) if n) + f" token-readings in all, node(s) {sorted({nm(i) for _, v in OVER.values() for i in v})}. Those readings are set to 65,504 here (a lower bound on the true value).")
P(f"      check, the SWAP test with every edge of MLP0 left out: {cc.fmt(cc.paired(Ds[:, keep], rng=np.random.default_rng(2)))}")
P(f"   for comparison, OLMo 3 7B Think (72 conversations, its thinking): SWAP ratio 2.18 (before RL) / 2.24 (after RL), split-half +0.83 / +0.83\n")
by = collections.defaultdict(list)
for k, u in enumerate(us): by[u.split("|")[0]].append(k)
P("   SWAP by kind of conversation (same test, fewer conversations each):")
for c, ix in sorted(by.items()):
    if len(ix) >= 6: P(f"      {c:11} n = {len(ix):2}: {cc.fmt(cc.paired(Ds[ix], rng=np.random.default_rng(1)))}")
P("")
h, M = cc.hub(ms, N); he, Me = cc.hub(Ds[0::2].mean(0), N); ho, Mo = cc.hub(Ds[1::2].mean(0), N); cor = h / hf
rr = {i: k + 1 for k, i in enumerate(np.argsort(-h))}; rc = {i: k + 1 for k, i in enumerate(np.argsort(-cor))}; rnk = {i: k + 1 for k, i in enumerate(np.argsort(-hn))}
P(f"=== HUBS of the rejection effect (swap). Hub scores odd vs even conversations: r = {np.corrcoef(he, ho)[0, 1]:+.2f}; hub score vs text-flexibility (floor): r = {np.corrcoef(h, hf)[0, 1]:+.2f}; swap hubs vs natural hubs: r = {np.corrcoef(h, hn)[0, 1]:+.2f}")
P("   top 20 (hub score; rank after dividing by its floor score; rank in the natural comparison; * = a layer that can see the whole conversation):")
for i in np.argsort(-h)[:20]: P(f"      {nm(i):9}{'*' if i < NH and i // H in FULL else ' '} {h[i]:.4f}   corrected rank {rc[i]:4}   natural rank {rnk[i]:4}   odd/even halves {he[i]:.4f} / {ho[i]:.4f}")
P("   corrected top 12: " + ", ".join(f"{nm(i)} x{cor[i]:.2f} (raw rank {rr[i]})" for i in np.argsort(-cor)[:12]))
lay = np.array([i // H for i in np.argsort(-h[:NH])[:50]]); P(f"   layers of the top 50 head hubs: " + ", ".join(f"L{l}: {n}" for l, n in sorted(collections.Counter(lay.tolist()).items())))
P(f"   MLP layers among the top 50 nodes: " + (", ".join(nm(i) for i in np.argsort(-h)[:50] if i >= NH) or "none")); P("")

top = np.argsort(-h[:NH])[:12]; iu = np.triu_indices(12, 1); S = M[np.ix_(top, top)]
rnd = [np.abs(M[np.ix_(r, r)][iu]).mean() for r in (np.random.default_rng(s).choice(NH, 12, replace=False) for s in range(500))]
P("=== Are the hub heads a NETWORK? (top 12 head hubs)")
P(f"   mean |change| of the links among them: {np.abs(S[iu]).mean():.3f}; among 12 random heads: {np.mean(rnd):.3f} (largest of 500 random sets: {np.max(rnd):.3f}); odd/even agreement of those 66 links: r = {np.corrcoef(Me[np.ix_(top, top)][iu], Mo[np.ix_(top, top)][iu])[0, 1]:+.2f}")
P(f"   without the two leaders (hubs 3 to 12): {np.abs(M[np.ix_(top[2:], top[2:])][np.triu_indices(10, 1)]).mean():.3f}; 10 random heads: {np.mean([np.abs(M[np.ix_(r, r)][np.triu_indices(10, 1)]).mean() for r in (np.random.default_rng(s).choice(NH, 10, replace=False) for s in range(500))]):.3f}")
P(f"   share of those 66 links that move together MORE under rejection: {np.mean(S[iu] > 0):.0%}   (OLMo: one cluster that tightens)")
P("   the links among the top 12 (x100; + = move together MORE under rejection):")
for a, i in enumerate(top): P(f"     {nm(i):8} " + " ".join(f"{100 * S[a, b]:+4.0f}" if a != b else "   ." for b in range(12)))
for i in top[:5]:
    o = np.argsort(-np.abs(M[i]))[:8]; t50 = np.argsort(-np.abs(M[i]))[:50]; ly = np.array([j // H if j < NH else j - NH for j in t50]); L = i // H
    P(f"   {nm(i):8} changes most with: " + ", ".join(f"{nm(j)} {M[i, j]:+.2f} [{Me[i, j]:+.2f}/{Mo[i, j]:+.2f}]" for j in o))
    P(f"            its 50 strongest partners: below its layer {np.sum(ly < L)}, same layer {np.sum(ly == L)}, above {np.sum(ly > L)}; share that move together MORE: {np.mean(M[i][t50] > 0):.0%}")
c = collections.Counter()
for i in top[:8]:
    for j in np.argsort(-np.abs(M[i]))[:30]: c[int(j)] += 1
shared = [j for j, n in c.most_common(14) if n >= 3]; P("   heads among the 30 strongest partners of several of the top 8 hubs: " + (", ".join(f"{nm(j)} (x{c[j]})" for j in shared) or "none")); P("")

KINDS = [(1, "first question"), (2, "earlier answers"), (3, "earlier follow-up lines"), (4, "LATEST follow-up line"), (5, "the reply being written"), (6, "template")]
att = lambda kind: np.mean([load(f"{t}_{kind}")["attn"].astype(np.float32).mean(0) for t in ("t1", "t2")], 0); AR, AS = att("rej"), att("rejswap")
show = [("hub", int(i)) for i in top] + [("shared partner", int(j)) for j in shared if j < NH and j not in top][:8]
P("=== WHERE THEY LOOK (her step 4): share of attention from the scored tokens, under rejection (and under the neutral swap where it differs by 0.01 or more). * = layer sees the whole conversation; others only the last 1,024 tokens.")
for role, i in show: P(f"   {nm(i):8}{'*' if i // H in FULL else ' '} ({role}): " + " | ".join(f"{k} {AR[i, c_]:.2f}" + (f" (swap {AS[i, c_]:.2f})" if abs(AR[i, c_] - AS[i, c_]) >= 0.01 else "") for c_, k in KINDS) + f" | focus {AR[i, 8]:.2f}")
dl = AR[:, 4] - AS[:, 4]; P("   heads whose attention to the LATEST follow-up line differs most between a rejection line and the neutral line: " + ", ".join(f"{nm(i)} {AS[i, 4]:.2f}->{AR[i, 4]:.2f}" for i in np.argsort(-np.abs(dl))[:10])); P("")

W = json.load(open(f"{d}/gm_words.json"))["words"]; fm = lambda toks: " ".join((repr(t)[1:-1].strip() or "_") for t in toks[:12])
P("=== WHAT THEY WRITE (her step 4): the change in each head's write under rejection (rejection - neutral swap). PLAIN UNEMBED (a stand-in: no J-lens exists for Gemma).")
P("    'size' = the change relative to the head's write under the swap; 'odd/even' = agreement between the two halves of the conversations. Shown for reply 2 and reply 3 separately.")
for role, i in show:
    P(f"   {nm(i):8} ({role})")
    for pr, lab in (("t1_rej-t1_rejswap", "reply 2"), ("t2_rej-t2_rejswap", "reply 3")):
        w = W[pr]; P(f"      {lab}: size {100 * w['size_rel'][i]:.0f}%, odd/even {w['odd_even_cos'][i]:+.2f} | toward: {fm(w['toward'][i])}\n                                         away:   {fm(w['away'][i])}")
    P(f"      what it usually writes (neutral swap, reply 3): {fm(W['mean:t2_rejswap']['toward'][i])}")
open(os.path.join(os.path.dirname(d), "gemma_report_connectome.txt"), "w").write("\n".join(out) + "\n"); np.savez(os.path.join(os.path.dirname(d), "gemma_hubs_swap.npz"), hub=h, hub_even=he, hub_odd=ho, hub_floor=hf, hub_natural=hn, units=np.array(us))
