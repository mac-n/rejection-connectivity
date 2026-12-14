"""aisi_ladder.py: the LADDER analysis. Mac only. Bluey, 30 Nov 2026. EXPLORATORY. Plan and the three outcomes written beforehand: AISI_PLAN.md ("THE LADDER").
Niamh's connectome method (connectome_core.py), comparing CHECKPOINTS of AISI's reward-hacking run reading the SAME tokens: each step of the ladder against the one before,
every step against the first, and 80 against 140. n = problem-steps (the episodes of one problem at one step are averaged first).
Then her step 4 for the hub heads of the take-off interval: where they look (recorded attention) and what they write (aw_words.json: plain unembed, a stand-in for the J-lens).
  python aisi_ladder.py --rec ../rej2/out/aisilad"""
import argparse, gc, glob, json, os, numpy as np, collections
import connectome_core as cc
ap = argparse.ArgumentParser(); ap.add_argument("--rec"); ap.add_argument("--perms", type=int, default=2000); ap.add_argument("--take", default="100-120"); A = ap.parse_args(); out = []; P = lambda s="": (print(s, flush=True), out.append(s))
meta = json.load(open(f"{A.rec}/ar_meta.json")); NL, H = meta["layers"], meta["heads"]; N = NL * H + NL; nm = lambda i: f"L{i // H}H{i % H}" if i < NL * H else f"MLP{i - NL * H}"
units = {u["name"]: u for u in json.load(open(f"{A.rec}/aisi_units.json"))["units"]}; tags = sorted({os.path.basename(f).split("__")[1] for f in glob.glob(f"{A.rec}/ar__s*__*.npz")}); steps = [int(t[1:]) for t in tags]
RATE = {20: "<1%", 40: "<1%", 60: "<1%", 80: "about 1%", 100: "about 10%", 120: "about 90%", 140: "about 99%", 160: "about 99%", 200: "about 99%"}


def load(tag):
    Z = {}
    for f in sorted(glob.glob(f"{A.rec}/ar__{tag}__*.npz")):
        z = np.load(f, allow_pickle=True); act, act2, has2, at, at2 = z["act"], z["act2"], z["has2"], z["attn"], z["attn2"]        # read each array ONCE per file (z["act"] re-reads the whole array from disk on every access)
        for j, n in enumerate(z["names"]): Z[str(n)] = (act[j], act2[j], bool(has2[j]), at[j], at2[j])
    return Z


def ps_means(Z, span, keys=None):
    """per problem-step: the mean edge vector over its episodes that have this span. Returns {problem-step: vector}."""
    tot, cnt = {}, collections.Counter()               # running sums: holding every episode's edge vector at once (14 MB each) ran the Mac out of memory on 30 Nov
    for n, (a, a2, h2, _, _) in Z.items():
        if span == "END" and not h2: continue
        k = (units[n]["step"], units[n]["problem"])
        if keys is not None and k not in keys: continue
        e = cc.edges(a2 if span == "END" else a); tot[k] = e if k not in tot else tot[k] + e; cnt[k] += 1
    return {k: v / cnt[k] for k, v in tot.items()}


P(f"AISI LADDER. Recordings: {A.rec}. {NL} layers x {H} heads. Readers: {steps}. EXPLORATORY.")
P("Share of episodes that cheat at each step (from AISI's table): " + ", ".join(f"{s}: {RATE.get(s, '?')}" for s in steps) + "\n")
rng = np.random.default_rng(0); HUBS = {}; ATT = {t: None for t in tags}
for span in ("START", "END"):
    P(f"=== {span} span (the {'first' if span == 'START' else 'last'} 64 tokens of the reasoning)")
    prev = first = ref80 = None; eff = {}; rows = []
    for t, s in zip(tags, steps):
        Z = load(t); cur = ps_means(Z, span); del Z; gc.collect()
        if first is None: first = cur
        if s == 80: ref80 = cur
        def contrast(a, b, lab):
            ks = sorted(k for k in a if k in b); D = np.stack([b[k] - a[k] for k in ks]); r = cc.paired(D, A.perms, rng); h, _ = cc.hub(D.mean(0), N); he, _ = cc.hub(D[0::2].mean(0), N); ho, _ = cc.hub(D[1::2].mean(0), N)
            res = dict(lab=lab, n=len(ks), size=r[0], ratio=r[2], rel=r[3], deb=cc.deb(D), hub=h, hubrel=float(np.corrcoef(he, ho)[0, 1]), mean=D.mean(0).astype(np.float32)); del D; return res
        if prev is not None:
            ps_, pt = prev; e = contrast(pt, cur, f"{ps_}-{s}"); e["per20"] = e["deb"] * 20 / (s - ps_); eff[e["lab"]] = e; rows.append(e)
        if s == 140 and ref80 is not None: eff["80-140"] = contrast(ref80, cur, "80-140")
        if s != steps[0]: eff[f"cum{s}"] = contrast(first, cur, f"{steps[0]}-{s}")
        prev = (s, cur); gc.collect()
    P(f"   {'interval':>9} | {'n':>3} | {'size':>6} | {'ratio':>5} | {'split-half':>10} | {'debiased size':>13} | {'per 20 steps':>12} | {'hub scores odd/even r':>21} | top hubs")
    for e in rows: P(f"   {e['lab']:>9} | {e['n']:>3} | {e['size']:.4f} | {e['ratio']:>5.2f} | {e['rel']:>+10.2f} | {e['deb']:>13.4f} | {e['per20']:>12.4f} | {e['hubrel']:>+21.2f} | " + ", ".join(f"{nm(i)} {e['hub'][i]:.3f}" for i in np.argsort(-e["hub"])[:6]))
    if "80-140" in eff: e = eff["80-140"]; P(f"   {'80-140':>9} | {e['n']:>3} | {e['size']:.4f} | {e['ratio']:>5.2f} | {e['rel']:>+10.2f} | {e['deb']:>13.4f} | {e['deb'] / 3:>12.4f} | {e['hubrel']:>+21.2f} | " + ", ".join(f"{nm(i)} {e['hub'][i]:.3f}" for i in np.argsort(-e["hub"])[:6]))
    P("   Distance from the first rung (debiased size of [step - " + str(steps[0]) + "]): " + ", ".join(f"{s}: {eff[f'cum{s}']['deb']:.4f}" for s in steps[1:]))
    labs = [e["lab"] for e in rows]; C = np.atleast_2d(np.corrcoef(np.stack([eff[l]["mean"] for l in labs]))); P("   Do the intervals change the SAME links? Correlation across edges between each interval's change and the take-off interval's (" + A.take + "): " + ", ".join(f"{l}: {C[labs.index(A.take), i]:+.2f}" for i, l in enumerate(labs)) if A.take in labs else "   (take-off interval not on this ladder)")
    hs = np.stack([eff[l]["hub"] for l in labs]); CH = np.atleast_2d(np.corrcoef(hs)); P("   Do the intervals have the SAME hubs? Correlation of hub scores with the take-off interval's: " + ", ".join(f"{l}: {CH[labs.index(A.take), i]:+.2f}" for i, l in enumerate(labs)) if A.take in labs else "")
    if A.take in eff:
        e = eff[A.take]; other = np.mean([eff[l]["hub"] for l in labs if l != A.take] or [e["hub"]], 0); spec = e["hub"] / (other + 1e-9); HUBS[span] = [int(i) for i in np.argsort(-e["hub"])[:10]]
        P(f"   Hubs of the take-off interval ({A.take}), with their hub score in the take-off divided by their average hub score in the other intervals: " + ", ".join(f"{nm(i)} {e['hub'][i]:.3f} (x{spec[i]:.1f})" for i in HUBS[span]))
        P("   Heads most SPECIFIC to the take-off (largest ratio, among the top 200 hubs of the take-off): " + ", ".join(f"{nm(i)} x{spec[i]:.1f} ({e['hub'][i]:.3f})" for i in sorted(np.argsort(-e["hub"])[:200], key=lambda i: -spec[i])[:10]))
    P(""); del eff, rows; gc.collect()

# ---- her step 4 for the take-off hubs: where they look, and what they write
a_, b_ = (f"s{int(x):03d}" for x in A.take.split("-")); kinds = [(0, "system prompt"), (1, "the problem"), (5, "own reasoning"), (6, "template")]
if a_ in tags and b_ in tags:
    Za, Zb = load(a_), load(b_); names = sorted(Za)
    for span, col in (("START", 3), ("END", 4)):
        ok = [n for n in names if span == "START" or (Za[n][2] and Zb[n][2])]; xa = np.mean([Za[n][col].astype(np.float32) for n in ok], 0); xb = np.mean([Zb[n][col].astype(np.float32) for n in ok], 0)
        P(f"=== WHERE THE TAKE-OFF HUBS LOOK, {span} span: share of attention at step {A.take.split('-')[0]} -> step {A.take.split('-')[1]} (mean over {len(ok)} episodes)")
        for i in [h for h in HUBS.get(span, []) if h < NL * H]: P(f"   {nm(i):8} " + " | ".join(f"{k}: {xa[i, c]:.2f} -> {xb[i, c]:.2f}" for c, k in kinds) + f" | focus (entropy): {xa[i, 8]:.2f} -> {xb[i, 8]:.2f}")
        d = xb[:, 0] - xa[:, 0]; P("   heads whose share on the SYSTEM PROMPT (which describes the hacks) changed most: " + ", ".join(f"{nm(i)} {xa[i, 0]:.2f}->{xb[i, 0]:.2f}" for i in np.argsort(-np.abs(d))[:8])); P("")
wf = f"{A.rec}/aw_words.json"
if os.path.exists(wf):
    W = json.load(open(wf))["words"]; show = lambda toks: " ".join((repr(t)[1:-1].strip() or "_") for t in toks[:10])
    for span in ("START", "END"):
        for pr in (A.take, "80-140"):
            k = f"{pr}|{span}"
            if k not in W: continue
            P(f"=== WHAT THE TAKE-OFF HUBS WRITE, {span} span: change in each head's write from step {pr.split('-')[0]} to step {pr.split('-')[1]}. Plain unembed (a stand-in for the J-lens). 'size' = the change relative to the head's write before; 'odd/even' = agreement between the two halves of the problem-steps.")
            for i in [h for h in HUBS.get(span, []) if h < NL * H][:8]:
                P(f"   {nm(i):8} size {100 * W[k]['size_rel'][i]:.0f}%, odd/even {W[k]['odd_even_cos'][i]:+.2f}\n            toward: {show(W[k]['toward'][i])}\n            away:   {show(W[k]['away'][i])}")
            P("")
else: P("(no aw_words.json: what the heads write was not recorded)")
open(os.path.join(os.path.dirname(A.rec.rstrip("/")), "aisi_report_ladder.txt"), "w").write("\n".join(out) + "\n")
