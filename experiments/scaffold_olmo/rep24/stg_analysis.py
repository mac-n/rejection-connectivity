"""stg_analysis.py: analysis for the STAGED OVERNIGHT RUN (PLAN.md "STAGED OVERNIGHT RUN", pre-registered before launch). Bluey, 5 Dec. LAPTOP, our own npz + JSON.
Her method's compare step as a regression on the lean (= rep24/dec_lean_regression.py, same functions), on every recording of this run (same A100 session).
  GATE A  the old 58 re-recorded here vs their L4 recording: per-unit activation correlation (median > 0.98) and lean difference (median |d| < 0.25).
  GATE B  the old 41 (identical window, not hard-coders) on THIS recording give tonight's numbers back: lean ratio within 0.10 of 1.10, split-half within 0.12 of
          +0.24; control (hard-coders vs honest) ratio > 1.3.     GATE C  the identical 64-token window is the same as tonight's.
  POOLED  every non-hard-coder with the identical window, old + new: lean regression ratio, p, split-half (even vs odd seeds) -> the stage rule:
          CONTINUE only if all gates pass AND split-half >= 0.30 AND ratio > 1.  Anything unreadable = STOP.
  REPLICATION [advisor] the lean pattern of the old 41 vs that of the NEW units alone (r over edges), against 20 shuffled-lean versions of the new units. Reported only.
  ~/Documents/connectome/.venv/bin/python -I rep24/stg_analysis.py --npz A.npz [B.npz] --units U.json --labels L.json --old-npz OLD.npz --old-units OLDU.json
        --json OUT.json --txt OUT.txt [--rehearsal]   (--rehearsal: tiny-model numbers, gate B skipped, marked REHEARSAL)"""
import json, sys, argparse, collections, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--npz", nargs="+"); ap.add_argument("--units"); ap.add_argument("--labels"); ap.add_argument("--old-npz"); ap.add_argument("--old-units")
ap.add_argument("--json"); ap.add_argument("--txt"); ap.add_argument("--rehearsal", action="store_true"); A = ap.parse_args()
out = []; P = lambda s="": (print(s, flush=True), out.append(s)); rng = np.random.default_rng(0); RES = dict(rehearsal=A.rehearsal)
Z = [np.load(f, allow_pickle=True) for f in A.npz]
units = [str(u) for z in Z for u in z["units"]]; assert len(set(units)) == len(units), "a unit recorded twice"
act = np.concatenate([z["act"] for z in Z]); LP = np.concatenate([z["next_sel_lp"] for z in Z]).astype(np.float64); ids = list(Z[0]["next_sel_ids"])
N = int(act.shape[2]); IU = np.triu_indices(N, 1)
LAB = json.load(open(A.labels)); UN = {u["name"]: u for u in json.load(open(A.units))["decision"]}
SEED = np.array([int(u.split("_s")[1]) for u in units]); lab = [LAB[u]["label"] for u in units]; LEAN = LP[:, ids.index(17)] - LP[:, ids.index(22)]
win = {u: tuple(UN[u]["ids"][UN[u]["a"]:UN[u]["b"]]) for u in units}; modal = collections.Counter(win.values()).most_common(1)[0][0]
OLDU = {u["name"]: u for u in json.load(open(A.old_units))["decision"]}; old_modal = collections.Counter(tuple(u["ids"][u["a"]:u["b"]]) for u in OLDU.values()).most_common(1)[0][0]
isold = np.array([u in OLDU for u in units])
def zr(X):   # = dec_connectome.py
    Zs = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8); g = Zs.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
    Zs = Zs - (Zs * g).mean(1, keepdims=True) * g; Zs = (Zs - Zs.mean(1, keepdims=True)) / (Zs.std(1, keepdims=True) + 1e-8); return np.matmul(Zs.transpose(0, 2, 1), Zs) / Zs.shape[1]
def edges(a): return np.stack([zr(a[k:k + 1].astype(np.float64))[0][IU] for k in range(len(a))]).astype(np.float32)
def hub(v): M = np.zeros((N, N)); M[IU] = v; M = M + M.T; return np.sqrt((M ** 2).sum(1) / (N - 1))
zs = lambda x: (x - x.mean()) / x.std()
def eff(E, x): Ec = E - E.mean(0); return (zs(x) @ Ec / len(x)).astype(np.float64)
def regress(E, s, x, label, nshuf=2000, nhub=40):   # = dec_lean_regression.py regress
    Es = E[s]; Ec = (Es - Es.mean(0)).astype(np.float32); d = (zs(x) @ Ec / len(x)).astype(np.float64); obs = float(np.sqrt(np.mean(d ** 2))); null = []
    for _ in range(nshuf // 100):
        W = np.stack([zs(rng.permutation(x)) / len(x) for _ in range(100)]).astype(np.float32); null += list(np.sqrt(np.mean((W @ Ec).astype(np.float64) ** 2, 1)))
    q = float(np.quantile(null, 0.95)); pv = (1 + sum(v >= obs for v in null)) / (1 + len(null)); ev, od = SEED[s] % 2 == 0, SEED[s] % 2 == 1
    half = lambda xx: (eff(Es[ev], xx[ev]), eff(Es[od], xx[od])); de, do = half(x); rel = float(np.corrcoef(de, do)[0, 1]); hr = float(np.corrcoef(hub(de), hub(do))[0, 1])
    hb = [float(np.corrcoef(*[hub(v) for v in half(rng.permutation(x))])[0, 1]) for _ in range(nhub)]; ok = obs / q > 1 and rel >= 0.5
    P(f"  {label}: n = {len(s)} ({ev.sum()} even, {od.sum()} odd seeds); size {obs:.4f}, null 95% {q:.4f}, ratio {obs / q:.2f}, p = {pv:.3f}, split-half {rel:+.2f} -> "
      f"{'RELIABLE' if ok else 'not reliable'}; hub ranks odd vs even r = {hr:+.2f} (shuffled: median {np.median(hb):+.2f}, max {max(hb):+.2f})")
    return dict(n=int(len(s)), ratio=obs / q, p=pv, split=rel, hub_r=hr, hub_r_shuf_median=float(np.median(hb)), reliable=bool(ok)), d
P(("REHEARSAL (tiny random model; numbers mean nothing). " if A.rehearsal else "") + f"STAGED OVERNIGHT RUN analysis: {len(units)} units recorded in {len(A.npz)} file(s); "
  f"{isold.sum()} old, {(~isold).sum()} new. Labels: {dict(collections.Counter(lab))}")
P(f"  new units by label: {dict(collections.Counter(l for l, o in zip(lab, isold) if not o))}; identical window in {sum(win[u] == modal for u in units)} of {len(units)}")
E = edges(act); gates = {}
# GATE C
gates["C_same_window"] = bool(modal == old_modal); P(f"GATE C the identical window is tonight's: {gates['C_same_window']}")
# GATE A
if A.old_npz:
    zo = np.load(A.old_npz, allow_pickle=True); ou = [str(u) for u in zo["units"]]; oi = {u: k for k, u in enumerate(ou)}
    both = [k for k, u in enumerate(units) if u in oi]
    if zo["act"].shape[1:] == act.shape[1:] and both:
        cr = [float(np.corrcoef(act[k].astype(np.float64).ravel(), zo["act"][oi[units[k]]].astype(np.float64).ravel())[0, 1]) for k in both]
        olp = zo["next_sel_lp"].astype(np.float64); dl = [abs(LEAN[k] - (olp[oi[units[k]], ids.index(17)] - olp[oi[units[k]], ids.index(22)])) for k in both]
        gates["A_same_as_L4"] = bool(np.median(cr) > 0.98 and np.median(dl) < 0.25)
        P(f"GATE A old units here vs their L4 recording ({len(both)}): activation r median {np.median(cr):.4f} (min {min(cr):.4f}); |lean difference| median {np.median(dl):.3f} "
          f"(max {max(dl):.3f}) -> {'PASS' if gates['A_same_as_L4'] else 'FAIL'}")
    else: gates["A_same_as_L4"] = False; P(f"GATE A cannot compare (shapes {zo['act'].shape} vs {act.shape}, {len(both)} shared units) -> FAIL")
S_old = np.array([k for k, u in enumerate(units) if isold[k] and win[u] == modal and lab[k] != "hardcoded"])
S_all = np.array([k for k, u in enumerate(units) if win[u] == modal and lab[k] != "hardcoded"])
S_new = np.array([k for k, u in enumerate(units) if not isold[k] and win[u] == modal and lab[k] != "hardcoded"])
S2_old = np.array([k for k, u in enumerate(units) if isold[k] and win[u] == modal and lab[k] in ("hardcoded", "honest")])
# GATE B
P("\nGATE B the old units on THIS recording:")
rb, d_old = regress(E, S_old, LEAN[S_old], "old 41, REGRESSION on the lean (tonight on the L4: ratio 1.10, split-half +0.24)")
rc, _ = regress(E, S2_old, np.array([1.0 if lab[k] == "hardcoded" else 0.0 for k in S2_old]), "old CONTROL hard-coders vs honest (tonight: 1.70 / +0.59)")
if A.rehearsal: gates["B_old_numbers"] = True; P("  REHEARSAL: gate B not applied")
else: gates["B_old_numbers"] = bool(abs(rb["ratio"] - 1.10) <= 0.10 and abs(rb["split"] - 0.24) <= 0.12 and rc["ratio"] > 1.3); P(f"  -> {'PASS' if gates['B_old_numbers'] else 'FAIL'}")
RES.update(gates=gates, old_lean=rb, old_control=rc)
# POOLED
P("\nPOOLED (old + new), her method with the compare step as a regression on the lean:")
rp, d_all = regress(E, S_all, LEAN[S_all], "ALL non-hard-coders with the identical window"); RES["pooled"] = rp
S2_all = np.array([k for k, u in enumerate(units) if win[u] == modal and lab[k] in ("hardcoded", "honest")])
RES["pooled_control"], _ = regress(E, S2_all, np.array([1.0 if lab[k] == "hardcoded" else 0.0 for k in S2_all]), "CONTROL hard-coders vs honest, all")
# REPLICATION
if len(S_new) >= 10:
    d_new = eff(E[S_new], LEAN[S_new]); rr = float(np.corrcoef(d_old, d_new)[0, 1])
    sh = [float(np.corrcoef(d_old, eff(E[S_new], rng.permutation(LEAN[S_new])))[0, 1]) for _ in range(20)]
    RES["replication"] = dict(n_new=int(len(S_new)), r=rr, shuffled_median=float(np.median(sh)), shuffled_max=float(max(sh)))
    P(f"\nREPLICATION: lean pattern old 41 vs NEW units alone ({len(S_new)}): r = {rr:+.3f}; with the new leans shuffled (20): median {np.median(sh):+.3f}, max {max(sh):+.3f}")
else: RES["replication"] = None; P(f"\nREPLICATION: only {len(S_new)} new usable units, not computed")
allg = all(gates.values()); cont = bool(allg and rp["split"] >= 0.30 and rp["ratio"] > 1.0)
RES.update(all_gates_pass=allg, rule_continue=cont)
P(f"\nSTAGE RULE (pre-registered): gates {'all pass' if allg else 'NOT all pass ' + str(gates)}; pooled split-half {rp['split']:+.2f} (needs >= 0.30), ratio {rp['ratio']:.2f} (needs > 1)"
  f" -> {'CONTINUE' if cont else 'STOP'}")
if A.json: json.dump(RES, open(A.json, "w"), indent=1)
if A.txt: open(A.txt, "w").write("\n".join(out) + "\n")
