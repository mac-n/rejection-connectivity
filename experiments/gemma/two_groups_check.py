"""two_groups_check.py: are "Gemma's two rejection networks" real? (advisor's check, 3 Dec 14:25, before any results table). Mac only. EXPLORATORY.
RULE (written before running): take the top 20 head hubs of the rejection effect (her hub score, SWAP, replies 2 and 3). A hub is TIGHTENING if more than half of its
50 strongest changed links move together MORE under rejection, LOOSENING if fewer than half. Check: the same call in odd and in even conversations.
Then: the neutral-reading links within each group and between them (do the loosening heads normally move together, and come apart?), and the change in those links.
OLMo after RL is run with the same rule for comparison."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"
def run(name, path, NH, N, H, ntop=20):
    E = {}
    for c in ("t1_rej", "t2_rej", "t1_rejswap", "t2_rejswap"):
        z = np.load(path(c), allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0; E[c] = {str(u): cc.edges(a[k]) for k, u in enumerate(z["units"])}
    us = sorted(set.intersection(*[set(v) for v in E.values()]))
    D = np.stack([(E["t1_rej"][u] + E["t2_rej"][u]) / 2 - (E["t1_rejswap"][u] + E["t2_rejswap"][u]) / 2 for u in us]); B = np.stack([(E["t1_rejswap"][u] + E["t2_rejswap"][u]) / 2 for u in us])
    h, M = cc.hub(D.mean(0), N); _, Me = cc.hub(D[0::2].mean(0), N); _, Mo = cc.hub(D[1::2].mean(0), N); _, Mb = cc.hub(B.mean(0), N)
    nm = lambda i: f"L{i // H}H{i % H}"; top = [int(i) for i in np.argsort(-h[:NH])[:ntop]]
    share = lambda MM, i: float(np.mean(MM[i][np.argsort(-np.abs(MM[i]))[:50]] > 0))
    print(f"\n=== {name}: {len(us)} conversations; top {ntop} head hubs; share of each hub's 50 strongest changed links that TIGHTEN (all / odd / even)")
    grp = {}
    for i in top:
        s, so, se = share(M, i), share(Me, i), share(Mo, i); g = "T" if s > 0.5 else "L"; grp[i] = g
        print(f"   {nm(i):8} {s:4.0%} / {so:4.0%} / {se:4.0%}  -> {'TIGHTENING' if g == 'T' else 'LOOSENING '}{'' if (so > 0.5) == (se > 0.5) == (s > 0.5) else '   (halves disagree)'}")
    T, L = [i for i in top if grp[i] == "T"], [i for i in top if grp[i] == "L"]
    def block(A, Bs, MM):
        v = [MM[a, b] for a in A for b in Bs if a != b]; return (np.mean(v), len(v)) if v else (float("nan"), 0)
    print(f"   tightening hubs: {len(T)}; loosening hubs: {len(L)}")
    for lab, A, Bs in (("within tightening", T, T), ("within loosening", L, L), ("between the groups", T, L)):
        b, n = block(A, Bs, Mb); c, _ = block(A, Bs, M); ce, _ = block(A, Bs, Me); co, _ = block(A, Bs, Mo)
        print(f"   {lab:19}: neutral reading mean r {b:+.2f}; change under rejection {c:+.3f} (odd {ce:+.3f} / even {co:+.3f}); {n} links")
    if L:
        print("   loosening hubs, neutral links among them (x100): " + "; ".join(f"{nm(a)}-{nm(b)} {100 * Mb[a, b]:+.0f} -> change {100 * M[a, b]:+.0f}" for k, a in enumerate(L) for b in L[k + 1:]))
        for i in L: print(f"   {nm(i):8} its 8 strongest changed links: " + ", ".join(f"{nm(j) if j < NH else 'MLP' + str(j - NH)} {M[i, j]:+.2f} (normally {Mb[i, j]:+.2f})" for j in np.argsort(-np.abs(M[i]))[:8]))
gm = json.load(open(f"{R}/gemma1/gm_meta.json")); H = gm["heads"]; NH = gm["layers"] * H
run("GEMMA 3 27B", lambda c: f"{R}/gemma1/gm__gemma__{c}.npz", NH, NH + gm["layers"], H)
run("OLMo 3 7B Think, after RL", lambda c: f"{R}/gnhr72/gr__final__{c}.npz", 1024, 1056, 32)
