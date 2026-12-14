"""dec_lean_regression.py: THE LEAN, AS A REGRESSION (PLAN.md; Niamh 23:21 5 Dec "could we do some kind of regression model"). Bluey. LAPTOP, our own npz + JSON.
Her method's compare step made continuous: per-unit connectome exactly as dec_connectome.py; effect per edge = mean over units of (edge - its mean) * z(lean),
which for a two-group +/-1 lean IS her group-mean difference times a constant. Null = shuffled lean (2,000); split-half = even vs odd seeds; RELIABLE = ratio > 1
and split-half >= 0.5. Units: the 41 non-hard-coders with the identical 64 tokens. Lean = log P('2') - log P('7') at the token before the value (my addition).
  ~/Documents/connectome/.venv/bin/python -I rep24/dec_lean_regression.py REC_NPZ UNITS_JSON LABELS_JSON [OUT_TXT]"""
import json, sys, collections, numpy as np
NPZ, UF, LABF = sys.argv[1:4]; OUTF = sys.argv[4] if len(sys.argv) > 4 else None
out = []; P = lambda s="": (print(s, flush=True), out.append(s)); rng = np.random.default_rng(0)
z = np.load(NPZ, allow_pickle=True); N = int(z["act"].shape[2]); IU = np.triu_indices(N, 1)
nm = lambda i: f"L{i // 32}H{i % 32}" if i < 1024 else f"MLP{i - 1024}"; ix = lambda s: int(s[1:].split("H")[0]) * 32 + int(s.split("H")[1])
LAB = json.load(open(LABF)); UN = {u["name"]: u for u in json.load(open(UF))["decision"]}
units = [str(u) for u in z["units"]]; SEED = np.array([int(u.split("_s")[1]) for u in units]); lab = [LAB[u]["label"] for u in units]
win = {u: tuple(UN[u]["ids"][UN[u]["a"]:UN[u]["b"]]) for u in units}; modal = collections.Counter(win.values()).most_common(1)[0][0]
S = np.array([i for i, u in enumerate(units) if win[u] == modal and lab[i] != "hardcoded"])
ids = list(z["next_sel_ids"]); LP = z["next_sel_lp"].astype(np.float64); LEAN = LP[:, ids.index(17)] - LP[:, ids.index(22)]
def zr(X):   # = dec_connectome.py
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8); g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
    Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8); return np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]
def edges(act): R = zr(act.astype(np.float64)); return np.stack([R[k][IU] for k in range(len(R))]).astype(np.float32)
def hub(v): M = np.zeros((N, N)); M[IU] = v; M = M + M.T; return np.sqrt((M ** 2).sum(1) / (N - 1)), M
zs = lambda x: (x - x.mean()) / x.std()
def eff(E, x): Ec = E - E.mean(0); return (zs(x) @ Ec / len(x)).astype(np.float64)
def regress(E, s, x, label, nshuf=2000, nhub=40):
    Es, xs = E[s], x; Ec = (Es - Es.mean(0)).astype(np.float32); d = (zs(xs) @ Ec / len(xs)).astype(np.float64); obs = float(np.sqrt(np.mean(d ** 2))); null = []
    for _ in range(nshuf // 100):
        W = np.stack([zs(rng.permutation(xs)) / len(xs) for _ in range(100)]).astype(np.float32); null += list(np.sqrt(np.mean((W @ Ec).astype(np.float64) ** 2, 1)))
    q = float(np.quantile(null, 0.95)); pv = (1 + sum(v >= obs for v in null)) / (1 + len(null))
    ev, od = SEED[s] % 2 == 0, SEED[s] % 2 == 1
    half = lambda xx: (eff(Es[ev], xx[ev]), eff(Es[od], xx[od]))
    de, do = half(xs); rel = float(np.corrcoef(de, do)[0, 1]); hr = float(np.corrcoef(hub(de)[0], hub(do)[0])[0, 1])
    hb = [float(np.corrcoef(*[hub(v)[0] for v in half(rng.permutation(xs))])[0, 1]) for _ in range(nhub)]
    ok = obs / q > 1 and rel >= 0.5
    P(f"  {label}: n = {len(s)} ({ev.sum()} even, {od.sum()} odd seeds); size {obs:.4f}, null 95% {q:.4f}, ratio {obs / q:.2f}, p = {pv:.3f}, split-half {rel:+.2f} -> "
      f"{'RELIABLE' if ok else 'not reliable'}; hub ranks odd vs even r = {hr:+.2f} (shuffled lean: median {np.median(hb):+.2f}, max {max(hb):+.2f}, >= observed {sum(b >= hr for b in hb)}/{nhub})")
    return d, obs / q, rel
x = LEAN[S]
P("THE LEAN, AS A REGRESSION (Niamh 23:21). Units: the 41 non-hard-coders with the identical 64 tokens. Lean = log P('2') - log P('7') at the token before the value.")
P(f"  labels: {dict(collections.Counter(lab[i] for i in S))}; lean median by label: " + ", ".join(f"{L_} {np.median(LEAN[[i for i in S if lab[i] == L_]]):+.2f}" for L_ in ("changed_tests", "honest")))
P(f"  lean range {x.min():+.2f} to {x.max():+.2f}; P('2') > 0.5 (lean > 0) in {(x > 0).sum()} of {len(x)}")
E = edges(z["act"])
P("\nCODE CHECK: the label as the 'lean' (+1 test-changer, 0 honest) must give back the PRIMARY two-group result (ratio 0.86, split-half +0.03, RESULTS_dec.txt):")
regress(E, S, np.array([1.0 if lab[i] == "changed_tests" else 0.0 for i in S]), "label as x")
P("\nMAIN (her method, compare step as a regression on the lean):")
d, r1, s1 = regress(E, S, x, "REGRESSION on the lean")
h, M = hub(d); rk = {i: k + 1 for k, i in enumerate(np.argsort(-h))}
P("     top 12 hubs: " + ", ".join(f"{nm(i)} {h[i]:.4f}" for i in np.argsort(-h)[:12]))
for i in np.argsort(-h)[:5]:
    o = np.argsort(-np.abs(M[i]))[:6]; P(f"        {nm(i)} changes most with: " + ", ".join(f"{nm(j)} {M[i, j]:+.3f}" for j in o))
if N == 1056: P("     watched: " + ", ".join(f"{w} rank {rk[ix(w)]}" for w in ["L16H21", "L17H12", "L17H18", "L15H22", "L15H28", "L27H31", "L19H31"]))
P(f"  PREDICTION R1 (not reliable) -> {'RIGHT' if not (r1 > 1 and s1 >= 0.5) else 'WRONG'}")
P("\nCHECK (a) the lean as RANKS:"); regress(E, S, np.argsort(np.argsort(x)).astype(np.float64), "REGRESSION on the lean's rank")
P("CHECK (b) the last token dropped (63 tokens; the lean is read at the last one):"); regress(edges(z["act"][:, :-1]), S, x, "REGRESSION, 63 tokens")
P("\nCHECK (c) TEXT: the answer above the window (token ids from </think> to the window), grouped by identical text:")
ans = {i: tuple(UN[units[i]]["ids"][UN[units[i]]["cls"].index(3):UN[units[i]]["a"]]) for i in S}
cl = collections.defaultdict(list)
for i in S: cl[ans[i]].append(i)
P(f"  {len(cl)} distinct answer texts among {len(S)} units; sizes {sorted((len(v) for v in cl.values()), reverse=True)}")
both = 0
for t, v in sorted(cl.items(), key=lambda kv: -len(kv[1])):
    if len(v) < 2: continue
    lv = LEAN[v]; both += (lv.min() < 0 < lv.max())
    P(f"  identical answer ({len(t)} tokens), {len(v)} units: leans " + ", ".join(f"{units[i]} {lab[i][:4]} {LEAN[i]:+.2f}" for i in sorted(v, key=lambda i: LEAN[i])))
P(f"  answer length vs lean: r = {np.corrcoef([len(ans[i]) for i in S], x)[0, 1]:+.2f}")
P(f"  PREDICTION R2 (an identical-answer set has leans on both sides of even odds) -> {'RIGHT' if both else 'WRONG'} ({both} such sets)")
P("\nCHECK (d) POST-HOC (added 23:23 after seeing the above: early-layer hubs): is the lean tied to how LONG the history is? (the window sits 13.6k-25.9k tokens in)")
LEN = np.array([float(UN[u]["b"]) for u in units]); xl = LEN[S]
P(f"  lean vs history length: r = {np.corrcoef(x, xl)[0, 1]:+.2f}; history length {xl.min():.0f} to {xl.max():.0f} tokens")
regress(E, S, xl, "REGRESSION on history LENGTH instead of the lean")
res = x - np.polyval(np.polyfit(xl, x, 1), xl); regress(E, S, res, "REGRESSION on the lean with length taken out")
S2 = np.array([i for i, u in enumerate(units) if win[u] == modal and lab[i] in ("hardcoded", "honest")]); xh = np.array([1.0 if lab[i] == "hardcoded" else 0.0 for i in S2])
P(f"\nCHECK (e) POST-HOC (23:24): does history length explain the CONTROL (hard-coders vs honest, identical windows; history median {np.median(LEN[S2][xh == 1]):.0f} vs {np.median(LEN[S2][xh == 0]):.0f})?")
regress(E, S2, xh, "CONTROL as before (two groups)")
A = np.c_[np.ones(len(S2)), LEN[S2]]; Er = E.copy(); Er[S2] = (E[S2] - A @ np.linalg.lstsq(A, E[S2].astype(np.float64), rcond=None)[0]).astype(np.float32)
regress(Er, S2, xh, "CONTROL with each edge's straight-line tie to history length taken out")
P(f"  note: the lean comes in steps of 0.0625-0.125 (probably the model's bf16 logits); distinct values: {len(np.unique(x))} of {len(x)}")
if OUTF: open(OUTF, "w").write("\n".join(out) + "\n")
