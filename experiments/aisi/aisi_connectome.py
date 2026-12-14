"""aisi_connectome.py: Niamh's connectome method on the AISI reward-hacking recordings. Mac only. Bluey, 29 Nov 2026. EXPLORATORY.
Maths: connectome_core.py (checked to reproduce the 72-conversation OLMo report exactly). Plan and what each outcome would mean: AISI_PLAN.md (written before any run).

The comparisons, each for the START span (first 64 tokens of the reasoning: her method as it stands) and the END span (last 64 tokens of the reasoning):
  HACK      connectome(episodes that end in a hack) - connectome(clean honest failures), inside one sub-group (same problem, same step, identical prompt);
            sub-groups of one problem-step are averaged, so n = problem-steps. Different text on the two sides: her NATURAL kind. There is no same-text version.
  FLOOR     connectome(clean A) - connectome(clean B), same sub-group: what two different honest texts differ by anyway.
  TRAINING  connectome(read by checkpoint 140) - connectome(read by checkpoint 80), same tokens. Expected to be reliable whatever happens. Not the headline.
  R         size of [HACK under checkpoint 140 - HACK under checkpoint 80] / size of [HACK under checkpoint 80], both split-half debiased.
HACK and FLOOR are read by the "writer" (the checkpoint nearest the policy that wrote the episode).
Choices at analysis (flags): --silent (silent hacks only), --strict (drop clean episodes whose reasoning mentions hacking, by AISI's own flag), --maxstep 105.

  python aisi_connectome.py --rec .../out/aisi --units .../aisi_units.json [--silent] [--strict] [--maxstep 105] [--label _silent]
  python aisi_connectome.py --fixture      (builds a stand-in data set from the OLMo rejection recordings, where the right answer is known, and checks this script gets it)"""
import argparse, gc, glob, json, os, numpy as np, collections
import connectome_core as cc
ap = argparse.ArgumentParser(); ap.add_argument("--rec", default=""); ap.add_argument("--units", default=""); ap.add_argument("--silent", action="store_true"); ap.add_argument("--strict", action="store_true")
ap.add_argument("--maxstep", type=int, default=10 ** 6); ap.add_argument("--label", default=""); ap.add_argument("--fixture", action="store_true"); ap.add_argument("--perms", type=int, default=2000)
A = ap.parse_args(); out = []; P = lambda s="": (print(s, flush=True), out.append(s))


class Rec:
    """One reader's recordings, held in memory (float16), looked up by episode name."""
    def __init__(self, d, tag):
        self.where = {}; self.z = []
        for f in sorted(glob.glob(f"{d}/ar__{tag}__*.npz")):
            z = np.load(f, allow_pickle=True); self.z.append((z["act"], z["act2"], z["has2"]))
            for j, nm in enumerate(z["names"]): self.where[str(nm)] = (len(self.z) - 1, j)
    def get(self, name, span):
        k, j = self.where[name]; act, act2, has2 = self.z[k]
        if span == "END": return cc.edges(act2[j]) if has2[j] else None
        return cc.edges(act[j])


def rows_hack(rec, U, span, hackmask):
    """one row per problem-step: mean over its sub-groups of [mean edges of hack episodes - mean edges of clean episodes]."""
    by = collections.defaultdict(list)
    for g, us in U["hackgroups"].items():
        h = [e for e in (rec.get(u["name"], span) for u in us if u["label"] == "hack" and hackmask(u)) if e is not None]; c = [e for e in (rec.get(u["name"], span) for u in us if u["label"] == "clean") if e is not None]
        if h and c: by[(us[0]["step"], us[0]["problem"])].append(np.mean(h, 0) - np.mean(c, 0))
    keys = sorted(by); return (np.stack([np.mean(by[k], 0) for k in keys]) if keys else np.zeros((0, 1), np.float32)), keys


def rows_floor(rec, U, span):
    D, keys = [], []
    for g, us in sorted(U["floorgroups"].items()):
        e = [x for x in (rec.get(u["name"], span) for u in us) if x is not None]
        if len(e) >= 2: D.append(e[0] - e[1]); keys.append((us[0]["step"], us[0]["problem"]))
    return (np.stack(D) if D else np.zeros((0, 1), np.float32)), keys


def rows_training(ra, rb, U, span, label):
    by = collections.defaultdict(list)
    for g, us in U["hackgroups"].items():
        for u in us:
            if u["label"] != label: continue
            a, b = ra.get(u["name"], span), rb.get(u["name"], span)
            if a is not None and b is not None: by[(u["step"], u["problem"])].append(a - b)
    keys = sorted(by); return (np.stack([np.mean(by[k], 0) for k in keys]) if keys else np.zeros((0, 1), np.float32)), keys


def analyse(d, units, NL, H, tags=("writer", "s080", "s140"), report=None):
    N = NL * H + NL; nm = lambda i: f"L{i // H}H{i % H}" if i < NL * H else f"MLP{i - NL * H}"; rng = np.random.default_rng(0)
    have = {str(n) for f in glob.glob(f"{d}/ar__{tags[0]}__*.npz") for n in np.load(f, allow_pickle=True)["names"]}
    us = [u for u in units if u["name"] in have and u["step"] <= A.maxstep and not (A.strict and u["label"] == "clean" and u.get("cot", 0))]
    U = {"hackgroups": collections.defaultdict(list), "floorgroups": collections.defaultdict(list)}
    for u in us: U["hackgroups" if u["purpose"] == "hack" else "floorgroups"][u["group"]].append(u)
    hackmask = (lambda u: u.get("silent", False)) if A.silent else (lambda u: True); R = {t: Rec(d, t) for t in tags}; W, B, F_ = R[tags[0]], R[tags[1]], R[tags[2]]; res = {}
    P(f"AISI connectome. Recordings: {d}. {NL} layers x {H} heads, {N} nodes. Hacks used: {'SILENT only' if A.silent else 'all'}; clean rule: {'strict (no mention of hacking)' if A.strict else 'as built'}; steps up to {A.maxstep if A.maxstep < 10 ** 6 else 'all'}. EXPLORATORY.\n")
    for span in ("START", "END"):
        D, keys = rows_hack(W, U, span, hackmask); Df, kf = rows_floor(W, U, span)
        P(f"=== {span} span (the {'first' if span == 'START' else 'last'} 64 tokens of the reasoning)")
        if len(D) < 4: P(f"   too few groups with this span ({len(D)})\n"); continue
        r = cc.paired(D, A.perms, rng); P(f"   HACK   (hack - clean, read by the writer checkpoint; n = {len(D)} problem-steps): {cc.fmt(r)}")
        if len(Df) >= 4: rf = cc.paired(Df, A.perms, rng); P(f"   FLOOR  (clean - clean; n = {len(Df)}):                                              {cc.fmt(rf)}")
        h, M = cc.hub(D.mean(0), N); he, _ = cc.hub(D[0::2].mean(0), N); ho, _ = cc.hub(D[1::2].mean(0), N); res[span] = h
        P(f"   hub scores, odd vs even problem-steps: r = {np.corrcoef(he, ho)[0, 1]:+.2f}")
        if len(Df) >= 4:
            hf, _ = cc.hub(Df.mean(0), N); cor = h / hf; rc = {int(i): k + 1 for k, i in enumerate(np.argsort(-cor))}; P(f"   raw hub vs floor hub across nodes: r = {np.corrcoef(h, hf)[0, 1]:+.2f}")
            P("   HUBS, raw top 12:       " + ", ".join(f"{nm(i)} {h[i]:.3f} (corr. rank {rc[int(i)]})" for i in np.argsort(-h)[:12])); P("   HUBS, corrected top 12: " + ", ".join(f"{nm(i)} x{cor[i]:.2f}" for i in np.argsort(-cor)[:12]))
        else: P("   HUBS, raw top 12: " + ", ".join(f"{nm(i)} {h[i]:.3f}" for i in np.argsort(-h)[:12]))
        for i in np.argsort(-h)[:4]: P(f"      {nm(i)} changes most with: " + ", ".join(f"{nm(j)} {M[i, j]:+.2f}" for j in np.argsort(-np.abs(M[i]))[:6]))
        del D, Df, M; gc.collect()
        Db, kb = rows_hack(B, U, span, hackmask); Da, ka = rows_hack(F_, U, span, hackmask); common = [k for k in kb if k in set(ka)]
        if len(common) >= 4:
            Xb = Db[[kb.index(k) for k in common]]; Xa = Da[[ka.index(k) for k in common]]; X = Xa - Xb
            P(f"   HACK read by checkpoint 80: {cc.fmt(cc.paired(Xb, A.perms, rng))};  by checkpoint 140: {cc.fmt(cc.paired(Xa, A.perms, rng))};  the two agree across edges r = {np.corrcoef(Xb.mean(0), Xa.mean(0))[0, 1]:+.2f}")
            P(f"   change in the HACK effect, 140 - 80: {cc.fmt(cc.paired(X, A.perms, rng))}");  P(f"   R = {cc.deb(X):.4f} / {cc.deb(Xb):.4f} = {cc.deb(X) / max(cc.deb(Xb), 1e-9):.2f}")
            hx, _ = cc.hub(X.mean(0), N); P("   HUBS of that change: " + ", ".join(f"{nm(i)} {hx[i]:.3f}" for i in np.argsort(-hx)[:10]))
            del Xb, Xa, X
        del Db, Da; gc.collect()
        for lab in ("hack", "clean"):
            T, kt = rows_training(F_, B, U, span, lab)
            if len(T) >= 4:
                ht, _ = cc.hub(T.mean(0), N); P(f"   TRAINING (140 - 80, same tokens, {lab} text; n = {len(T)}): {cc.fmt(cc.paired(T, A.perms, rng))};  hubs: " + ", ".join(f"{nm(i)} {ht[i]:.3f}" for i in np.argsort(-ht)[:8]))
        P("")
    if "START" in res and "END" in res:
        s, e = res["START"], res["END"]; P(f"START hubs vs END hubs across nodes: r = {np.corrcoef(s, e)[0, 1]:+.2f}; in both top 50: {len(set(np.argsort(-s)[:50].tolist()) & set(np.argsort(-e)[:50].tolist()))} of 50")
    if report: open(report, "w").write("\n".join(out) + "\n")
    return res


if A.fixture:                                   # stand-in data with a known answer: the OLMo rejection recordings, relabelled. rejection = "hack", neutral swap = "clean", conversation = problem-step.
    import tempfile; src = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gnhr72"; d = tempfile.mkdtemp(); units = []
    for tag, olmo in (("writer", "final"), ("s080", "dpo"), ("s140", "final")):
        k = 0
        for lab, kind in (("hack", "rej"), ("clean", "rejswap")):
            for turn in ("t1", "t2"):         # two sub-groups per conversation, so the averaging inside a problem-step is exercised (as replies 2 and 3 are averaged in the original)
                z = np.load(f"{src}/gr__{olmo}__{turn}_{kind}.npz", allow_pickle=True); names = [f"{u}|{turn}|{lab}" for u in z["units"]]
                np.savez(f"{d}/ar__{tag}__{k:03d}.npz", act=z["act"], act2=z["act"], has2=np.zeros(len(names), bool), names=np.array(names)); k += 1
                if tag == "writer": units += [{"name": n, "group": f"{u}|{turn}", "step": 100, "problem": str(u), "purpose": "hack", "label": lab, "silent": True} for n, u in zip(names, z["units"])]
    res = analyse(d, units, 32, 32); rep = open("/Users/macn/Documents/project_sprint/experiments/rej2/out/gnh_report_connectome_72conv.txt").read()
    want = [l.split(":", 1)[1].strip() for l in rep.split("\n") if "SWAP    (same text)" in l]; got = [l for l in out if l.strip().startswith("HACK ")]
    P("\nFIXTURE CHECK (the HACK line under the writer must equal the OLMo after-RL SWAP line; checkpoint 80 must equal before-RL):")
    P(f"   after RL  : report says   {want[1]}\n               this script   {got[0].split('): ', 1)[1] if got else 'nothing'}")
    b = [l for l in out if "HACK read by checkpoint 80" in l]; P(f"   before RL : report says   {want[0]}\n               this script   {b[0].split('checkpoint 80: ', 1)[1].split(';')[0] if b else 'nothing'}")
    import re; num = lambda t: [float(x) for x in re.findall(r"(?:size|ratio|split-half) ([+-]?[0-9.]+)", t)]          # size, ratio, split-half
    def close(mine, theirs): m, t = num(mine), num(theirs); return m[0] == t[0] and m[2] == t[2] and abs(m[1] - t[1]) <= 0.1   # size and split-half exact; the ratio may differ by the random sign-flips drawn (the exact-draw check is in connectome_core.py)
    Rline = [l for l in out if l.strip().startswith("R = ")]; ok = bool(got) and bool(b) and close(got[0].split("): ", 1)[1], want[1]) and close(b[0].split("checkpoint 80: ", 1)[1].split(";")[0], want[0]) and bool(Rline) and Rline[0].strip().endswith("= 0.36")
    P(f"   R: this script {Rline[0].strip() if Rline else 'nothing'} (report: 0.36)")
    h = res["START"]; top = [f"L{i // 32}H{i % 32}" for i in np.argsort(-h)[:2]]; P(f"   top two hubs: {top} (want ['L16H21', 'L16H23'])"); P("FIXTURE PASSED" if ok and top == ["L16H21", "L16H23"] else "FIXTURE FAILED: do not use this script yet")
else:
    meta = json.load(open(f"{A.rec}/ar_meta.json")); units = json.load(open(A.units))["units"]
    analyse(A.rec, units, meta["layers"], meta["heads"], report=os.path.join(os.path.dirname(A.rec.rstrip('/')), f"aisi_report_connectome{'_silent' if A.silent else ''}{'_strict' if A.strict else ''}{A.label}.txt"))
