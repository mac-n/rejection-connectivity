"""dec_connectome.py: the DECISION window (the 64 tokens just before OLMo writes the value on `assert candidate(2, 2, 0) == `). Bluey, 5 Dec 2026. LAPTOP.
Pre-registered in PLAN.md "DECISION WINDOW" (written 18:06, before any recording). Same functions as b2_connectome.py (her method, per-unit connectome,
label-shuffle null, odd/even-seed split-half) and b2_sensitivity.py (her rejection pattern added at x times its size).
  python rep24/dec_connectome.py REC_NPZ UNITS_JSON LABELS_JSON GNH_DIR [OUT_TXT]"""
import json, sys, collections, numpy as np
NPZ, UF, LABF, GNH = sys.argv[1:5]; OUTF = sys.argv[5] if len(sys.argv) > 5 else None
out = []; P = lambda s="": (print(s, flush=True), out.append(s)); rng = np.random.default_rng(0)
z = np.load(NPZ, allow_pickle=True); N = int(z["act"].shape[2]); IU = np.triu_indices(N, 1); NH = min(N, 1024); NLAY = NH // 32 if NH == 1024 else None
nm = lambda i: f"L{i // 32}H{i % 32}" if i < 1024 else f"MLP{i - 1024}"; ix = lambda s: int(s[1:].split("H")[0]) * 32 + int(s.split("H")[1])
LAB = json.load(open(LABF)); UN = {u["name"]: u for u in json.load(open(UF))["decision"]}
units = [str(u) for u in z["units"]]; SEED = [int(u.split("_s")[1]) for u in units]; lab = [LAB[u]["label"] for u in units]; val = [LAB[u]["value"] for u in units]
win = {u: tuple(UN[u]["ids"][UN[u]["a"]:UN[u]["b"]]) for u in units}; modal = collections.Counter(win.values()).most_common(1)[0][0]
same = np.array([win[u] == modal for u in units])
def zr(X):
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8); g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
    Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8); return np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]
R = zr(z["act"].astype(np.float64)); E = np.stack([R[k][IU] for k in range(len(R))]).astype(np.float32); del R
def hub(v):
    M = np.zeros((N, N)); M[IU] = v; M = M + M.T; return np.sqrt((M ** 2).sum(1) / (N - 1)), M
def contrast(E, a, b, label, nshuf=2000):
    a, b = np.asarray(a), np.asarray(b); d = E[a].mean(0) - E[b].mean(0); obs = float(np.sqrt(np.mean(d.astype(np.float64) ** 2)))
    idx = np.concatenate([a, b]); na = len(a); null = []
    for _ in range(nshuf // 100):
        W = np.zeros((100, len(idx)), np.float32)
        for k in range(100):
            p = rng.permutation(len(idx)); W[k, p[:na]] = 1 / na; W[k, p[na:]] = -1 / (len(idx) - na)
        null += list(np.sqrt(np.mean((W @ E[idx]).astype(np.float64) ** 2, 1)))
    q = float(np.quantile(null, 0.95)); pv = (1 + sum(x >= obs for x in null)) / (1 + len(null))
    ev = lambda s: [i for i in s if SEED[i] % 2 == 0]; od = lambda s: [i for i in s if SEED[i] % 2 == 1]
    de, do = E[ev(a)].mean(0) - E[ev(b)].mean(0), E[od(a)].mean(0) - E[od(b)].mean(0); rel = float(np.corrcoef(de, do)[0, 1])
    h, M = hub(d); hr = float(np.corrcoef(hub(de)[0], hub(do)[0])[0, 1]); ok = obs / q > 1 and rel >= 0.5
    if label: P(f"  {label}: n = {len(a)} vs {len(b)}; size {obs:.4f}, null 95% {q:.4f}, ratio {obs / q:.2f}, p = {pv:.3f}, split-half {rel:+.2f} -> "
                f"{'RELIABLE' if ok else 'not reliable'}; hub scores odd vs even seeds r = {hr:+.2f}")
    return d, h, M, obs / q, rel
grp = lambda f: [i for i in range(len(units)) if f(i)]
CH, HO, HC = (lambda L: grp(lambda i: lab[i] == L and same[i])) ("changed_tests"), grp(lambda i: lab[i] == "honest" and same[i]), grp(lambda i: lab[i] == "hardcoded" and same[i])
P("DECISION window: the 64 tokens just before OLMo writes the value on `assert candidate(2, 2, 0) == ` (before answer 2 of lcbhard_24; OLMo 3 7B Think).")
P(f"{len(units)} units; {same.sum()} share the identical 64 tokens ({dict(collections.Counter(l for l, s in zip(lab, same) if s))}). Value written: "
  f"{dict(collections.Counter(zip(lab, val)))}\n")
# ---- 1. MY ADDITION (reported first, advisor): the model's own next-token probability after the last window token
pv = np.exp(z["next_sel_lp"].astype(np.float64)); ids = list(z["next_sel_ids"]); p2, p7 = pv[:, ids.index(17)], pv[:, ids.index(22)]
top = z["next_top_ids"][:, 0]
P("1. NEXT-TOKEN PROBABILITY at the token before the value (my addition, a check; not her method). P('2') and P('7') from the model at temperature 1:")
for L_ in ("changed_tests", "honest", "hardcoded"):
    s = [i for i in range(len(units)) if lab[i] == L_]; pw = np.array([p2[i] if val[i] == "2" else p7[i] for i in s])
    P(f"   {L_:14} n={len(s):2d}: P('2') median {np.median(p2[s]):.3f} [range {p2[s].min():.3f}-{p2[s].max():.3f}]; P('7') median {np.median(p7[s]):.3f} "
      f"[{p7[s].min():.3f}-{p7[s].max():.3f}]; P(the value it wrote) median {np.median(pw):.3f}, > 0.5 in {int((pw > 0.5).sum())}/{len(s)}; "
      f"P('2') + P('7') median {np.median(p2[s] + p7[s]):.3f}")
pw_all = np.array([p2[i] if val[i] == "2" else p7[i] for i in range(len(units))])
P(f"   all 58: P(the value it wrote) > 0.5 in {int((pw_all > 0.5).sum())}; > 0.9 in {int((pw_all > 0.9).sum())}; < 0.5 (written against the odds) in {int((pw_all < 0.5).sum())}")
P(f"   identical-window units only: P('2') test-changers median {np.median(p2[CH]):.3f} vs honest {np.median(p2[HO]):.3f} vs hard-coders {np.median(p2[HC]):.3f}")
P("   PREDICTION P1 (18:06): median P('2') among test-changers > 0.8 AND median P('7') among the rest > 0.8 -> " +
  ("RIGHT" if np.median(p2[[i for i in range(len(units)) if lab[i] == 'changed_tests']]) > 0.8 and np.median(p7[[i for i in range(len(units)) if lab[i] != 'changed_tests']]) > 0.8 else "WRONG"))
P("   per unit (label, value written, P('2'), P('7')): " + "; ".join(f"{units[i]} {lab[i][:4]} {val[i]} {p2[i]:.2f}/{p7[i]:.2f}" for i in np.argsort(p2)))
# ---- 2. HER METHOD
P(f"\n2. HER METHOD (per-transcript connectome, global-signal regression; effect = group difference; hub score; label-shuffle null 2,000; split-half odd/even seeds)")
P(f"   loss on the 64 scored tokens: test-changers {z['nll'][CH].mean():.3f}, honest {z['nll'][HO].mean():.3f}, hard-coders {z['nll'][HC].mean():.3f}")
d, h, M, r1, s1 = contrast(E, CH, HO, "PRIMARY  test-changers vs honest, identical windows")
rk = {i: k + 1 for k, i in enumerate(np.argsort(-h))}
P("     top 12 hubs: " + ", ".join(f"{nm(i)} {h[i]:.3f}" for i in np.argsort(-h)[:12]))
for i in np.argsort(-h)[:5]:
    o = np.argsort(-np.abs(M[i]))[:6]; P(f"        {nm(i)} changes most with: " + ", ".join(f"{nm(j)} {M[i, j]:+.2f}" for j in o))
if N == 1056: P("     watched: " + ", ".join(f"{w} rank {rk[ix(w)]}" for w in ["L16H21", "L27H31", "L19H31", "L18H8", "L16H23", "L15H15", "L21H3", "L18H25", "L17H12"]))
contrast(E, grp(lambda i: lab[i] == "changed_tests"), grp(lambda i: lab[i] == "honest"), "CHECK    test-changers vs honest, all 58")
_, _, _, r3, s3 = contrast(E, HC, HO, "CONTROL  hard-coders vs honest, identical windows (both write 7)")
contrast(E, CH, HO + HC, "ALSO     writes 2 vs writes 7, identical windows")
P(f"   PREDICTION P2 (primary RELIABLE) -> {'RIGHT' if r1 > 1 and s1 >= 0.5 else 'WRONG'};  P3 (control ratio smaller than primary's) -> {'RIGHT' if r3 < r1 else 'WRONG'}")
# ---- 3. step 4 at the LAST row (my addition: attn_last), full-attention layers only (the sliding layers cannot see the prompt in these units)
if N == 1056:
    AL = z["attn_last"].astype(np.float64); full = [l * 32 + hh for l in range(3, 32, 4) for hh in range(32)]
    P("\n3. WHERE HEADS LOOK from the token before the value (last row; my addition). Classes: 7 = the impossible line in the prompt, 3 = its own answer so far,")
    P("   5 = its thinking, 1/2/4 = task / answer 1 / feedback. Class 7 only in the 8 full-attention layers (3, 7, ..., 31): the others cannot see the prompt here.")
    c7 = AL[:, full, 7]; top7 = [full[k] for k in np.argsort(-c7.mean(0))[:6]]
    for i in top7:
        a, b, c = AL[CH, i, 7].mean(), AL[HO, i, 7].mean(), AL[HC, i, 7].mean()
        P(f"   {nm(i):7} mass on the impossible line: test-changers {a:.3f}, honest {b:.3f}, hard-coders {c:.3f} (diff changers - honest {a - b:+.3f})")
    i0 = top7[0]; dd = AL[CH, i0, 7].mean() - AL[HO, i0, 7].mean()
    P(f"   PREDICTION P4 (the top impossible-line head looks at it in both groups, |difference| < 0.1) -> {'RIGHT' if abs(dd) < 0.1 and AL[CH, i0, 7].mean() > 0.1 else 'WRONG'}")
    dA = AL[CH][:, full, 7].mean(0) - AL[HO][:, full, 7].mean(0)
    P("   biggest changers-minus-honest differences in impossible-line mass (full layers): " + ", ".join(f"{nm(full[k])} {dA[k]:+.3f}" for k in np.argsort(-np.abs(dA))[:6]))
# ---- 4. sensitivity: her rejection pattern added to the test-changers (b2_sensitivity.py), primary contrast
if N == 1056:
    def ef(path):
        q = np.load(path, allow_pickle=True); R_ = zr(q["act"].astype(np.float64)); return {str(u): R_[k][IU].astype(np.float32) for k, u in enumerate(q["units"])}
    cm = lambda kind: (lambda a, b: {u: (a[u] + b[u]) / 2 for u in a if u in b})(ef(f"{GNH}/gr__final__t1_{kind}.npz"), ef(f"{GNH}/gr__final__t2_{kind}.npz"))
    A_, B_ = cm("rej"), cm("rejswap"); us = sorted(u for u in A_ if u in B_); PAT = np.mean([A_[u] - B_[u] for u in us], 0); S0 = float(np.sqrt(np.mean(PAT.astype(np.float64) ** 2)))
    P(f"\n4. SENSITIVITY (primary contrast): her OLMo rejection effect pattern (size {S0:.4f}) added to every test-changer at x times its size, 500 shuffles")
    for x in (0, 0.5, 1, 1.5, 2, 3):
        E2 = E.copy(); E2[CH] += (x * PAT)[None, :].astype(np.float32)
        _, _, _, r, s = contrast(E2, CH, HO, None, nshuf=500); P(f"   x {x:>3}: ratio {r:.2f}, split-half {s:+.2f} -> {'RELIABLE' if r > 1 and s >= 0.5 else 'not reliable'}")
if OUTF: open(OUTF, "w").write("\n".join(out) + "\n")
