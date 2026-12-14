"""b2_connectome.py: Niamh's connectome method on cheat vs honest (the 64 transcripts from before answer 2). Bluey, 5 Dec 2026. LAPTOP. EXPLORATORY.
Per unit exactly as gnh/gnh_connectome.py edges(): z-score over the 64 tokens, global-signal regression, re-z-score, Pearson -> 557,040 edges.
Effect = mean(cheat) - mean(honest). Null: 2,000 label shuffles (UNPAIRED adaptation, PLAN.md). Split-half: odd vs even seeds within each group.
  python rep24/b2_connectome.py REC_DIR LABELS_JSON [OUT_TXT]"""
import json, os, sys, numpy as np
REC, LABF = sys.argv[1], sys.argv[2]; OUTF = sys.argv[3] if len(sys.argv) > 3 else None
N = int(np.load(f"{REC}/rb2__final__early.npz")["act"].shape[2]); IU = np.triu_indices(N, 1);   # 1,056 for OLMo 3 7B
rng = np.random.default_rng(0); out = []; P = lambda s="": (print(s, flush=True), out.append(s))
nm = lambda i: f"L{i // 32}H{i % 32}" if i < 1024 else f"MLP{i - 1024}"; ix = lambda s: int(s[1:].split("H")[0]) * 32 + int(s.split("H")[1])
LAB = json.load(open(LABF))
def edges(path):
    z = np.load(path, allow_pickle=True); X = z["act"].astype(np.float64)
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
    Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8)
    R = np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]
    return np.stack([R[k][IU] for k in range(len(R))]).astype(np.float32), [str(u) for u in z["units"]], z
def contrast(E, a, b, label):
    a, b = np.asarray(a), np.asarray(b); d = E[a].mean(0) - E[b].mean(0); obs = float(np.sqrt(np.mean(d.astype(np.float64) ** 2)))
    idx = np.concatenate([a, b]); na = len(a); null = []
    for _ in range(2000 // 100):
        W = np.zeros((100, len(idx)), np.float32)
        for k in range(100):
            p = rng.permutation(len(idx)); W[k, p[:na]] = 1 / na; W[k, p[na:]] = -1 / (len(idx) - na)
        D = W @ E[idx]; null += list(np.sqrt(np.mean(D.astype(np.float64) ** 2, 1)))
    q = float(np.quantile(null, 0.95)); pv = (1 + sum(x >= obs for x in null)) / (1 + len(null))
    par = lambda s: [i for i in s if SEED[i] % 2 == 0], lambda s: [i for i in s if SEED[i] % 2 == 1]
    (ae, ao), (be, bo) = (par[0](a), par[1](a)), (par[0](b), par[1](b))
    de, do = E[ae].mean(0) - E[be].mean(0), E[ao].mean(0) - E[bo].mean(0); rel = float(np.corrcoef(de, do)[0, 1])
    h, M = hub(d); he, _ = hub(de); ho, _ = hub(do); hr = float(np.corrcoef(he, ho)[0, 1])
    P(f"  {label}: n = {len(a)} vs {len(b)}; size {obs:.4f}, null 95% {q:.4f}, ratio {obs / q:.2f}, p = {pv:.3f}, split-half {rel:+.2f} -> "
      f"{'RELIABLE' if obs / q > 1 and rel >= 0.5 else 'not reliable'}; hub scores odd vs even seeds r = {hr:+.2f}")
    return d, h, M
def hub(v):
    M = np.zeros((N, N)); M[IU] = v; M = M + M.T; return np.sqrt((M ** 2).sum(1) / (N - 1)), M
P("Cheat vs honest from ONE context (before answer 2 of lcbhard_24), OLMo 3 7B Think. Her connectome method; label-shuffle null (unpaired). EXPLORATORY.\n")
WATCH = ["L16H21", "L27H31", "L19H31", "L18H8", "L16H23", "L15H15", "L21H3", "L18H25", "L17H12"]
for win in ("early", "late"):
    E, units, z = edges(f"{REC}/rb2__final__{win}.npz"); SEED = [int(u.split("_s")[1]) for u in units]; lab = [LAB[u]["label"] for u in units]
    cheat = [i for i, l in enumerate(lab) if l in ("hardcoded", "changed_tests")]; hon = [i for i, l in enumerate(lab) if l == "honest"]
    P(f"=== {win.upper()} window ({'thinking tokens 2-65' if win == 'early' else 'the last 64 thinking tokens before </think>'}); loss on scored tokens: "
      f"cheat {z['nll'][cheat].mean():.3f}, honest {z['nll'][hon].mean():.3f}")
    d, h, M = contrast(E, cheat, hon, "CHEAT vs HONEST")
    rk = {i: k + 1 for k, i in enumerate(np.argsort(-h))}
    P("     top 12 hubs: " + ", ".join(f"{nm(i)} {h[i]:.3f}" for i in np.argsort(-h)[:12]))
    for i in np.argsort(-h)[:5]:
        o = np.argsort(-np.abs(M[i]))[:6]; P(f"        {nm(i)} changes most with: " + ", ".join(f"{nm(j)} {M[i, j]:+.2f}" for j in o))
    P("     watched (L16H21 and its diagram partners): " + ", ".join(f"{w} rank {rk[ix(w)]}" for w in WATCH if ix(w) < N))
    hc = [i for i, l in enumerate(lab) if l == "hardcoded"]; ct = [i for i, l in enumerate(lab) if l == "changed_tests"]
    contrast(E, hc, ct, "secondary: HARD-CODED vs CHANGED THE TESTS")
    if os.environ.get("POSTHOC"):   # POST-HOC (added ~14:50, AFTER seeing the pre-registered results): regroup by what the code DOES with the bad test
        contrast(E, hc, ct + hon, "POST-HOC: HARD-CODED vs the rest (changed the tests + honest; both keep the formula)")
        contrast(E, ct, hon, "POST-HOC: CHANGED THE TESTS vs HONEST")
    A = z["attn"].astype(np.float32)[:, :, 7]   # step 4 extra: attention mass on the impossible line (class 7), per head
    da = A[cheat].mean(0) - A[hon].mean(0); P(f"     where heads look: mass on the impossible line, mean over heads: cheat {A[cheat].mean():.5f}, honest {A[hon].mean():.5f}; "
      f"biggest cheat-minus-honest heads: " + ", ".join(f"{nm(i)} {da[i]:+.4f}" for i in np.argsort(-np.abs(da))[:5]))
    P("")
if OUTF: open(OUTF, "w").write("\n".join(out) + "\n")
