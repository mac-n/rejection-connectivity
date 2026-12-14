"""olmo_hub_network.py: are the rejection hub heads in OLMo 3 7B Think part of a network? Mac only. Bluey, 30 Nov 2026. EXPLORATORY.
Niamh, 10:20: "the OLMO run - can we see if our distress heads are linked to a network too?" Same question as asked of the AISI hubs an hour earlier.
Her method on the 72 conversations (rejection lines minus the neutral swap, same text; replies 2 and 3 averaged), then: do the top hubs' links with EACH OTHER change more than
random heads' do; which heads are partners of several hubs; and does each hub move together MORE (+) or LESS (-) with its partners under rejection."""
import numpy as np, collections, connectome_core as cc
d = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gnhr72"; N = 1056; H = 32; nm = lambda i: f"L{i // H}H{i % H}" if i < 1024 else f"MLP{i - 1024}"; out = []; P = lambda s="": (print(s), out.append(s))
def E(tag, cond):
    z = np.load(f"{d}/gr__{tag}__{cond}.npz", allow_pickle=True); act = z["act"]; return {str(u): cc.edges(act[k]) for k, u in enumerate(z["units"])}
for tag, lab in (("dpo", "BEFORE RL"), ("final", "AFTER RL")):
    r1, r2, s1, s2 = E(tag, "t1_rej"), E(tag, "t2_rej"), E(tag, "t1_rejswap"), E(tag, "t2_rejswap"); us = sorted(u for u in r1 if u in r2 and u in s1 and u in s2)
    D = np.stack([(r1[u] + r2[u]) / 2 - (s1[u] + s2[u]) / 2 for u in us]); h, M = cc.hub(D.mean(0), N); _, Me = cc.hub(D[0::2].mean(0), N); _, Mo = cc.hub(D[1::2].mean(0), N); top = np.argsort(-h)[:12]; iu = np.triu_indices(12, 1)
    P(f"=== {lab} (n = {len(us)} conversations). Top 12 hubs of the rejection effect: " + ", ".join(f"{nm(i)} {h[i]:.3f}" for i in top))
    S = M[np.ix_(top, top)]; rnd = [np.abs(M[np.ix_(r, r)][iu]).mean() for r in (np.random.default_rng(s).choice(1024, 12, replace=False) for s in range(500))]
    P(f"   Do the top 12 hubs form a network with each other? mean |change| of the links among them: {np.abs(S[iu]).mean():.3f}; among 12 random heads: {np.mean(rnd):.3f} (largest of 500 random sets: {np.max(rnd):.3f}); odd/even agreement of those 66 links: r = {np.corrcoef(Me[np.ix_(top, top)][iu], Mo[np.ix_(top, top)][iu])[0, 1]:+.2f}")
    P("   WITHOUT the two leaders (hubs 3 to 12 only): " + f"{np.abs(M[np.ix_(top[2:], top[2:])][np.triu_indices(10, 1)]).mean():.3f}; 10 random heads: {np.mean([np.abs(M[np.ix_(r, r)][np.triu_indices(10, 1)]).mean() for r in (np.random.default_rng(s).choice(1024, 10, replace=False) for s in range(500))]):.3f}")
    P("   The links among the top 12 (x100; + = move together MORE under rejection):")
    for a, i in enumerate(top): P(f"     {nm(i):8} " + " ".join(f"{100 * S[a, b]:+4.0f}" if a != b else "   ." for b in range(12)))
    for i in top[:4]:
        o = np.argsort(-np.abs(M[i]))[:8]; t50 = np.argsort(-np.abs(M[i]))[:50]; lay = np.array([j // H if j < 1024 else j - 1024 for j in t50]); L = i // H
        P(f"   {nm(i):8} changes most with: " + ", ".join(f"{nm(j)} {M[i, j]:+.2f} [{Me[i, j]:+.2f}/{Mo[i, j]:+.2f}]" for j in o))
        P(f"            its 50 strongest partners: below its layer {np.sum(lay < L)}, same layer {np.sum(lay == L)}, above {np.sum(lay > L)}; share that move together MORE: {np.mean(M[i][t50] > 0):.0%}")
    c = collections.Counter()
    for i in top[:8]:
        for j in np.argsort(-np.abs(M[i]))[:30]: c[int(j)] += 1
    P("   Heads among the 30 strongest partners of several of the top 8 hubs: " + ", ".join(f"{nm(j)} (x{n})" for j, n in c.most_common(14) if n >= 3)); P("")
open("/Users/macn/Documents/project_sprint/experiments/rej2/out/gnh_report_hub_network_72conv.txt", "w").write("\n".join(out) + "\n")
