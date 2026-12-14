"""dec_subwindow_check.py (Bluey, 5 Dec, written 23:35-23:36; PLAN "LONGER WINDOW? free check first", prediction written 23:35 before running). LAPTOP.
Sub-windows of the existing 64-token DECISION recording: does the shuffled-null size fall as the window grows, and do the two real effects (CONTROL, POSITION) grow?
  ~/Documents/connectome/.venv/bin/python -I rep24/dec_subwindow_check.py REC_NPZ UNITS_JSON LABELS_JSON [OUT_TXT]"""
import json, sys, collections, numpy as np
NPZ, UF, LABF = sys.argv[1:4]; OUTF = sys.argv[4] if len(sys.argv) > 4 else None
out = []; P = lambda s="": (print(s, flush=True), out.append(s)); rng = np.random.default_rng(0)
z = np.load(NPZ, allow_pickle=True); N = int(z["act"].shape[2]); IU = np.triu_indices(N, 1)
LAB = json.load(open(LABF)); UN = {u["name"]: u for u in json.load(open(UF))["decision"]}
units = [str(u) for u in z["units"]]; SEED = np.array([int(u.split("_s")[1]) for u in units]); lab = [LAB[u]["label"] for u in units]
win = {u: tuple(UN[u]["ids"][UN[u]["a"]:UN[u]["b"]]) for u in units}; modal = collections.Counter(win.values()).most_common(1)[0][0]
S = np.array([i for i, u in enumerate(units) if win[u] == modal and lab[i] != "hardcoded"]); S2 = np.array([i for i, u in enumerate(units) if win[u] == modal and lab[i] in ("hardcoded", "honest")])
ids = list(z["next_sel_ids"]); LP = z["next_sel_lp"].astype(np.float64); LEAN = LP[:, ids.index(17)] - LP[:, ids.index(22)]; LEN = np.array([float(UN[u]["b"]) for u in units])
def zr(X):   # = dec_connectome.py
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8); g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
    Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8); return np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]
def edges(act): R = zr(act.astype(np.float64)); return np.stack([R[k][IU] for k in range(len(R))]).astype(np.float32)
zs = lambda x: (x - x.mean()) / x.std()
def eff(E, x): Ec = E - E.mean(0); return (zs(x) @ Ec / len(x)).astype(np.float64)
def regress(E, s, x, nshuf=1000):   # = dec_lean_regression.py regress, numbers only
    Es = E[s]; Ec = (Es - Es.mean(0)).astype(np.float32); d = (zs(x) @ Ec / len(x)).astype(np.float64); obs = float(np.sqrt(np.mean(d ** 2))); null = []
    for _ in range(nshuf // 100):
        W = np.stack([zs(rng.permutation(x)) / len(x) for _ in range(100)]).astype(np.float32); null += list(np.sqrt(np.mean((W @ Ec).astype(np.float64) ** 2, 1)))
    q = float(np.quantile(null, 0.95)); ev, od = SEED[s] % 2 == 0, SEED[s] % 2 == 1
    rel = float(np.corrcoef(eff(Es[ev], x[ev]), eff(Es[od], x[od]))[0, 1]); return obs, q, obs / q, rel
xh = np.array([1.0 if lab[i] == "hardcoded" else 0.0 for i in S2])
P("SUB-WINDOWS of the 64-token DECISION recording (tokens counted from the window start; the value comes right after token 64).")
P(f"{'window':16} {'null95 lean':>11} {'CONTROL ratio / split':>22} {'POSITION ratio / split':>23} {'LEAN ratio / split':>19}")
res = {}
for name, sl in (("last 16 (49-64)", slice(48, 64)), ("last 32 (33-64)", slice(32, 64)), ("first 32 (1-32)", slice(0, 32)), ("all 64", slice(0, 64))):
    E = edges(z["act"][:, sl]); c = regress(E, S2, xh); p = regress(E, S, LEN[S]); l = regress(E, S, LEAN[S]); res[name] = (l[1], c, p, l)
    P(f"{name:16} {l[1]:11.4f} {c[2]:12.2f} / {c[3]:+.2f} {p[2]:14.2f} / {p[3]:+.2f} {l[2]:11.2f} / {l[3]:+.2f}")
r = res["last 16 (49-64)"][0] / res["all 64"][0]
P(f"null(16) / null(64) = {r:.2f} (1/sqrt(length) would give 2.00). PREDICTION 1.3-1.9 -> {'RIGHT' if 1.3 <= r <= 1.9 else 'WRONG'}")
c16, c64 = res["last 16 (49-64)"][1][2], res["all 64"][1][2]; p16, p64 = res["last 16 (49-64)"][2][2], res["all 64"][2][2]
P(f"control ratio 16 -> 64: {c16:.2f} -> {c64:.2f}; position ratio 16 -> 64: {p16:.2f} -> {p64:.2f}. PREDICTION both higher at 64 -> {'RIGHT' if c64 > c16 and p64 > p16 else 'WRONG'}")
if OUTF: open(OUTF, "w").write("\n".join(out) + "\n")
