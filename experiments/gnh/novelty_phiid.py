"""novelty_phiid.py: the closest method in the literature by its signal, run on our recordings. Bluey, 29 Nov 2026. Mac only. EXPLORATORY.
For Niamh's session 2 commitment: "Test the closest similar method from the literature to check if methodological novelty."

THEIR METHOD (Urbina-Rodriguez et al. 2026, "A Brain-like Synergistic Core in LLMs Drives Behaviour and Learning", arXiv:2601.06851), as the paper states it:
  - signal: "the L2 norm of attention outputs for each head across all response tokens" (the same per-head signal as Niamh's connectome), 100 generated tokens per prompt;
  - for every pair of heads, Integrated Information Decomposition of the time-delayed mutual information between (the pair now) and (the pair one step later);
    "temporally persistent synergy and redundancy as our notions of synergy and redundancy", "using the implementation provided by Mediano et al.";
  - per head: average its synergy and its redundancy over all pairs it is in, over time and prompts; rank heads by each; subtract the ranks = "synergy-redundancy rank".
THIS IS A RECONSTRUCTION, not their code (each point marked so it can be found):
  # RECONSTRUCTION 1: Bluey wrote the decomposition from the published definitions (Mediano et al.), 16 atoms from 9 mutual informations and 7 redundancies.
  #                   It has NOT been checked against Mediano's reference implementation (that would mean downloading and running outside code).
  # RECONSTRUCTION 2: the paper text read on 29 Nov does not state the estimator settings. Used: Gaussian estimator, lag of 1 token, minimum-mutual-information
  #                   redundancy. These are the usual settings of the implementation they cite, but that is Bluey's recollection, not something read in the paper.
  # STAND-IN 3:       our series are the first 64 tokens of a reply being READ; theirs are 100 tokens being GENERATED. Attention heads only (1,024).
  # EXTENSION (Bluey's, not in their paper): they never compare conditions. "Summarise, then subtract" = each head's mean synergy (and redundancy) under rejection
  #                   minus under the neutral swap, paired by conversation.

WHAT EACH OUTCOME WOULD MEAN (written before the first run on real data):
  A. Their own ranking (inside the rejection reading) puts L16H21 / L16H23 at an extreme (most synergistic or most redundant): a known method already singles them out.
  B. A is false but the per-head CHANGE in synergy or redundancy finds them, reliably: again the contrast between conditions is what matters.
  C. Neither: this method does not see what the connectome sees.
  python novelty_phiid.py selftest | time | run | report   [--dir .../out/gnhr72]"""
import argparse, numpy as np, os, time
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--dir", default="/Users/macn/Documents/project_sprint/experiments/rej2/out/gnhr72"); ap.add_argument("--perms", type=int, default=2000)
A = ap.parse_args(); NH = 1024; rng = np.random.default_rng(0); OUT = os.path.join(os.path.dirname(A.dir), "novelty_phiid"); os.makedirs(OUT, exist_ok=True)
nm = lambda i: f"L{i // 32}H{i % 32}"; HUBS = {"L16H21": 16 * 32 + 21, "L16H23": 16 * 32 + 23}

# ---- the decomposition. Atoms: (what the past holds) -> (what the future holds); r = redundant, x = only first unit, y = only second, s = synergistic.
ATOMS = [p + "t" + f for p in "rxys" for f in "rxys"]; ix = {a: k for k, a in enumerate(ATOMS)}
def row(ps, fs):
    v = np.zeros(16)
    for p in ps:
        for f in fs: v[ix[p + "t" + f]] = 1
    return v
K = np.stack([row("r", "r"),                                                 # rtr (double redundancy, given by the redundancy function)
              row("r", "rx"), row("r", "ry"), row("r", "rxys"),              # redundancy of the two pasts about: future x; future y; both futures
              row("rx", "r"), row("ry", "r"), row("rxys", "r"),              # redundancy of the two futures about: past x; past y; both pasts
              row("rx", "rx"), row("rx", "ry"), row("ry", "rx"), row("ry", "ry"),   # I(x;x'), I(x;y'), I(y;x'), I(y;y')
              row("rxys", "rx"), row("rxys", "ry"), row("rx", "rxys"), row("ry", "rxys"), row("rxys", "rxys")])  # I(xy;x'), I(xy;y'), I(x;x'y'), I(y;x'y'), I(xy;x'y')
assert np.linalg.matrix_rank(K) == 16; KINV = np.linalg.inv(K)


def phiid_pairs(X, I, J):
    """X: tokens x units. For each pair (I[k], J[k]): persistent synergy (sts), persistent redundancy (rtr), and total time-delayed mutual information. Gaussian, lag 1, MMI."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8); p, f = Z[:-1], Z[1:]; p = p - p.mean(0); f = f - f.mean(0); n = len(p)
    Spp, Sff, Spf = p.T @ p / n, f.T @ f / n, p.T @ f / n
    M = np.empty((len(I), 4, 4))                                             # order: x now, y now, x next, y next
    M[:, 0, 0], M[:, 0, 1], M[:, 0, 2], M[:, 0, 3] = Spp[I, I], Spp[I, J], Spf[I, I], Spf[I, J]
    M[:, 1, 1], M[:, 1, 2], M[:, 1, 3] = Spp[J, J], Spf[J, I], Spf[J, J]
    M[:, 2, 2], M[:, 2, 3], M[:, 3, 3] = Sff[I, I], Sff[I, J], Sff[J, J]
    for a in range(4):
        for b in range(a): M[:, a, b] = M[:, b, a]
        M[:, a, a] += 1e-6                                                   # tiny ridge so near-identical heads do not give a singular matrix
    ld = lambda *s: np.linalg.slogdet(M[:, np.array(s)[:, None], np.array(s)[None, :]])[1]
    L = {s: ld(*s) for s in [(0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3), (0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3), (0, 1, 2, 3)]}
    mi = lambda a, b: 0.5 * (L[a] + L[b] - L[tuple(sorted(a + b))])
    Ixa, Ixb, Iya, Iyb = mi((0,), (2,)), mi((0,), (3,)), mi((1,), (2,)), mi((1,), (3,))
    Ixya, Ixyb, Ixab, Iyab, Itot = mi((0, 1), (2,)), mi((0, 1), (3,)), mi((0,), (2, 3)), mi((1,), (2, 3)), mi((0, 1), (2, 3))
    known = np.stack([np.minimum(np.minimum(Ixa, Ixb), np.minimum(Iya, Iyb)), np.minimum(Ixa, Iya), np.minimum(Ixb, Iyb), np.minimum(Ixab, Iyab),
                      np.minimum(Ixa, Ixb), np.minimum(Iya, Iyb), np.minimum(Ixya, Ixyb), Ixa, Ixb, Iya, Iyb, Ixya, Ixyb, Ixab, Iyab, Itot], 1)
    at = known @ KINV.T; return at[:, ix["sts"]], at[:, ix["rtr"]], Itot, at


def per_head(X):
    I, J = np.triu_indices(X.shape[1], 1); s, r, _, _ = phiid_pairs(X, I, J); n = X.shape[1]
    return (np.bincount(I, s, n) + np.bincount(J, s, n)) / (n - 1), (np.bincount(I, r, n) + np.bincount(J, r, n)) / (n - 1)


def selftest():
    T = 20000; e = rng.standard_normal; I, J = np.array([0]), np.array([1]); show = lambda lab, X: (lambda s, r, t, at: print(f"  {lab}: synergy {s[0]:.3f}, redundancy {r[0]:.3f}, total {t[0]:.3f}, atoms sum {at[0].sum():.3f}, most negative atom {at[0].min():+.3f}"))(*phiid_pairs(X, I, J))
    def ar(a, T):
        x = np.zeros(T)
        for t in range(1, T): x[t] = a * x[t - 1] + e()
        return x
    print("Self-test on made-up series with a known answer (20,000 steps each):")
    show("1. two independent noise series       (expect all about 0)          ", np.stack([e(T), e(T)], 1))
    c = ar(0.9, T); show("2. two noisy copies of one slow series (expect redundancy high, synergy low)", np.stack([c + 0.3 * e(T), c + 0.3 * e(T)], 1))
    d = ar(0.9, T); u = 6 * e(T); show("3. only the DIFFERENCE of the two is predictable (expect synergy high, redundancy low)", np.stack([(u + d) / 2, (u - d) / 2], 1))
    show("4. two independent slow series        (expect synergy and redundancy both about 0; information is unique)", np.stack([ar(0.9, T), ar(0.9, T)], 1))
    print("Short-series check (64 steps, like our recordings), case 1 repeated 200 times: ", end="")
    v = np.array([[q[0] for q in phiid_pairs(np.stack([e(64), e(64)], 1), I, J)[:2]] for _ in range(200)]); print(f"mean synergy {v[:, 0].mean():.3f}, mean redundancy {v[:, 1].mean():.3f} (the bias to expect from short series)")


def load(tag, cond):
    z = np.load(f"{A.dir}/gr__{tag}__{cond}.npz", allow_pickle=True); return z["act"], [str(u) for u in z["units"]]


def run(limit=None):
    for tag in ("final", "dpo"):
        for kind in ("rej", "rejswap"):
            for turn in ("t1", "t2"):
                fn = f"{OUT}/{tag}__{turn}_{kind}.npz"
                if os.path.exists(fn) and not limit: continue
                X, us = load(tag, f"{turn}_{kind}"); S, R = [], []; t0 = time.time()
                for k in range(len(us) if not limit else limit):
                    s, r = per_head(X[k][:, :NH].astype(np.float64)); S.append(s); R.append(r)
                print(f"{tag} {turn}_{kind}: {len(S)} items, {(time.time() - t0) / len(S):.2f} s per item", flush=True)
                if limit: return
                np.savez(fn, syn=np.stack(S), red=np.stack(R), units=np.array(us))   # saved as each file finishes, so a stop loses at most one file


def report():
    out = []; P = lambda s="": (print(s, flush=True), out.append(s)); rank_of = lambda v: {int(i): k + 1 for k, i in enumerate(np.argsort(-v))}
    def checks(D):
        n = len(D); obs = float(np.sqrt(np.mean(D.mean(0) ** 2))); S = rng.choice([-1.0, 1.0], size=(A.perms, n)); null = np.sqrt(np.mean(((S @ D) / n) ** 2, 1)); q = float(np.quantile(null, 0.95))
        rel = float(np.corrcoef(D[0::2].mean(0), D[1::2].mean(0))[0, 1]); return f"ratio {obs / q:.2f}, split-half {rel:+.2f} -> {'RELIABLE' if obs / q > 1 and rel >= 0.5 else 'not reliable'}"
    spear = lambda a, b: float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
    P("Urbina-Rodriguez-style synergy and redundancy (closest by signal) on our recordings. A RECONSTRUCTION, see the top of novelty_phiid.py. EXPLORATORY.\n")
    for tag, lab in (("dpo", "BEFORE RL"), ("final", "AFTER RL")):
        def conv(kind):
            d = {}
            for turn in ("t1", "t2"):
                z = np.load(f"{OUT}/{tag}__{turn}_{kind}.npz", allow_pickle=True)
                for k, u in enumerate(z["units"]): d.setdefault(str(u), []).append((z["syn"][k], z["red"][k]))
            return {u: (sum(x[0] for x in v) / 2, sum(x[1] for x in v) / 2) for u, v in d.items() if len(v) == 2}
        rej, swp = conv("rej"), conv("rejswap"); us = sorted(u for u in rej if u in swp); hub = np.load(os.path.join(os.path.dirname(A.dir), f"novelty_zheng_{tag}.npz"))["hub"]
        syn = np.mean([rej[u][0] for u in us], 0); red = np.mean([rej[u][1] for u in us], 0); grad = np.argsort(np.argsort(syn)) - np.argsort(np.argsort(red))
        P(f"=== {lab} (n = {len(us)} conversations)")
        rs, rr, rg = rank_of(syn), rank_of(red), rank_of(grad.astype(float))
        P("   1. THEIR WAY, rejection reading: " + "; ".join(f"{k}: synergy rank {rs[i]}, redundancy rank {rr[i]}, synergy-redundancy rank {rg[i]} (of 1024; 1 = most synergistic)" for k, i in HUBS.items()))
        P("      most synergistic 8: " + ", ".join(nm(i) for i in np.argsort(-grad)[:8]) + "; most redundant 8: " + ", ".join(nm(i) for i in np.argsort(grad)[:8]))
        P(f"      mean synergy-redundancy rank by layer, layers 0-31: " + " ".join(f"{grad.reshape(32, 32).mean(1)[l]:+.0f}" for l in range(32)))
        P(f"      rank agreement with Niamh's hub score over all heads (Spearman): synergy {spear(syn, hub):+.2f}, redundancy {spear(red, hub):+.2f}, synergy-redundancy rank {spear(grad, hub):+.2f}")
        for name, j in (("synergy", 0), ("redundancy", 1)):
            D = np.stack([rej[u][j] - swp[u][j] for u in us]); m = D.mean(0); r = rank_of(np.abs(m)); top50 = set(np.argsort(-np.abs(m))[:50].tolist())
            P(f"   2. SUMMARISE THEN SUBTRACT (Bluey's extension), change in each head's {name}: {checks(D)}")
            P("      " + ", ".join(f"{k} rank {r[i]} of 1024 (change {m[i]:+.4f})" for k, i in HUBS.items()) + "; top 8 by |change|: " + ", ".join(f"{nm(i)} {m[i]:+.4f}" for i in np.argsort(-np.abs(m))[:8]))
            P(f"      overlap of this top 50 with Niamh's top 50: {len(top50 & set(np.argsort(-hub)[:50].tolist()))} of 50; rank agreement over all heads (Spearman): {spear(np.abs(m), hub):+.2f}")
        P("")
    open(os.path.join(os.path.dirname(A.dir), "novelty_phiid_report.txt"), "w").write("\n".join(out) + "\n")


{"selftest": selftest, "time": lambda: run(limit=2), "run": run, "report": report}[A.mode]()
