"""stg_splithalf_null.py (Bluey, 6 Dec, post-hoc [advisor]; prediction in PLAN.md written 01:27 before running). LAPTOP.
The split-half (even vs odd seeds, r over 557,040 edges) under SHUFFLED x: lean (pooled 73, old 41), label (control 59). And the replication r (old 41 pattern vs
the new units' pattern) under shuffled new leans. Same functions as stg_analysis.py.
  ~/Documents/connectome/.venv/bin/python -I rep24/stg_splithalf_null.py REC_NPZ UNITS_JSON LABELS_JSON OLD_UNITS_JSON [NSHUF] [OUT_TXT]"""
import json, sys, collections, numpy as np
NPZ, UF, LABF, OLDF = sys.argv[1:5]; NS = int(sys.argv[5]) if len(sys.argv) > 5 else 200; OUTF = sys.argv[6] if len(sys.argv) > 6 else None
out = []; P = lambda s="": (print(s, flush=True), out.append(s)); rng = np.random.default_rng(1)
z = np.load(NPZ, allow_pickle=True); units = [str(u) for u in z["units"]]; N = z["act"].shape[2]; IU = np.triu_indices(N, 1)
LAB = json.load(open(LABF)); UN = {u["name"]: u for u in json.load(open(UF))["decision"]}; OLD = {u["name"] for u in json.load(open(OLDF))["decision"]}
SEED = np.array([int(u.split("_s")[1]) for u in units]); lab = [LAB[u]["label"] for u in units]
LP = z["next_sel_lp"].astype(np.float64); ids = list(z["next_sel_ids"]); LEAN = LP[:, ids.index(17)] - LP[:, ids.index(22)]
win = {u: tuple(UN[u]["ids"][UN[u]["a"]:UN[u]["b"]]) for u in units}; modal = collections.Counter(win.values()).most_common(1)[0][0]
def zr(X):
    Zs = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8); g = Zs.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
    Zs = Zs - (Zs * g).mean(1, keepdims=True) * g; Zs = (Zs - Zs.mean(1, keepdims=True)) / (Zs.std(1, keepdims=True) + 1e-8); return np.matmul(Zs.transpose(0, 2, 1), Zs) / Zs.shape[1]
E = np.stack([zr(z["act"][k:k + 1].astype(np.float64))[0][IU] for k in range(len(units))]).astype(np.float32)
zs = lambda x: (x - x.mean()) / x.std()
def eff(Es, x): return (zs(x).astype(np.float32) @ (Es - Es.mean(0)) / len(x)).astype(np.float64)
def split(s, x):
    ev, od = SEED[s] % 2 == 0, SEED[s] % 2 == 1
    if x[ev].std() == 0 or x[od].std() == 0: return np.nan
    return float(np.corrcoef(eff(E[s][ev], x[ev]), eff(E[s][od], x[od]))[0, 1])
def report(name, s, x):
    obs = split(s, x); null = np.array([split(s, rng.permutation(x)) for _ in range(NS)]); null = null[np.isfinite(null)]
    P(f"{name}: n = {len(s)}; observed split-half {obs:+.3f}; SHUFFLED ({len(null)}): mean {null.mean():+.3f}, SD {null.std():.3f}, 95th pct {np.quantile(null, 0.95):+.3f}, "
      f"max {null.max():+.3f}; shuffles >= observed: {(null >= obs).sum()} ({(null >= obs).mean():.1%})")
    return obs, null
S_all = np.array([k for k, u in enumerate(units) if win[u] == modal and lab[k] != "hardcoded"]); S_old = np.array([k for k in S_all if units[k] in OLD])
S_new = np.array([k for k in S_all if units[k] not in OLD]); S2 = np.array([k for k, u in enumerate(units) if win[u] == modal and lab[k] in ("hardcoded", "honest")])
P(f"POST-HOC: split-half under shuffled x ({NS} shuffles each). Recording {NPZ.split('/')[-1]}, {len(units)} units.")
report("LEAN pooled", S_all, LEAN[S_all]); report("LEAN old 41", S_old, LEAN[S_old])
report("CONTROL label (hard-coders vs honest)", S2, np.array([1.0 if lab[k] == "hardcoded" else 0.0 for k in S2]))
d_old = eff(E[S_old], LEAN[S_old]); r = float(np.corrcoef(d_old, eff(E[S_new], LEAN[S_new]))[0, 1])
rn = np.array([float(np.corrcoef(d_old, eff(E[S_new], rng.permutation(LEAN[S_new])))[0, 1]) for _ in range(NS)])
P(f"REPLICATION old 41 vs new {len(S_new)}: r {r:+.3f}; SHUFFLED new leans ({NS}): mean {rn.mean():+.3f}, SD {rn.std():.3f}, 95th pct {np.quantile(rn, 0.95):+.3f}; "
  f">= observed: {(rn >= r).sum()} ({(rn >= r).mean():.1%})")
if OUTF: open(OUTF, "w").write("\n".join(out) + "\n")
