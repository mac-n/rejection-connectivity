"""gnh_connectome.py: Niamh's connectome method on the "Gemma Needs Help" conversations. Bluey, 22 Nov 2026. Mac only. EXPLORATORY first pass.
Method as published (frames_r.py / rej1_analyse.py, same code): 1,056 nodes (1,024 head-output sizes + 32 MLP-output sizes), 64 scored tokens
per reply; per item z-score, global-signal regression, Pearson over the 64 tokens -> one 1056 x 1056 connectome per item. Effects are differences
of connectomes, paired by conversation. Size = RMS over the 557,040 edges; null = sign-flip over conversations; split-half = odd vs even conversations.
Replies 2 and 3 of a conversation are averaged first, so n = conversations (not readings).
  rejection effect, SWAP:    FC(rejection lines) - FC(same text, neutral lines swapped in)
  rejection effect, NATURAL: FC(rejection conversation) - FC(conversation written under neutral lines); FLOOR: the two runs' first replies
  R (as published) = size of [effect after RL - effect before RL] / size of [effect before RL], both split-half debiased
  hub score of a node = RMS of the effect over its 1,055 edges; corrected = divided by its hub score in the FLOOR contrast (text-only flexibility)
  python gnh_connectome.py [--dir .../out/gnhr] [--raw]"""
import argparse, numpy as np, os
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="/Users/macn/Documents/project_sprint/experiments/rej2/out/gnhr"); ap.add_argument("--raw", action="store_true"); ap.add_argument("--perms", type=int, default=2000); ap.add_argument("--label", default="")  # --label: suffix for the report file, so a rerun never overwrites the 22 Nov 24-conversation report
A = ap.parse_args(); N = 1056; IU = np.triu_indices(N, 1); rng = np.random.default_rng(0); out = []; P = lambda s="": (print(s, flush=True), out.append(s))
nm = lambda i: f"L{i // 32}H{i % 32}" if i < 1024 else f"MLP{i - 1024}"


def edges(tag, cond):
    z = np.load(f"{A.dir}/gr__{tag}__{cond}.npz", allow_pickle=True); X = z["act"].astype(np.float64)
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    if not A.raw:
        g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
        Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8)
    R = np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]
    return {str(u): R[k][IU].astype(np.float32) for k, u in enumerate(z["units"])}


_c = {}
def E(tag, cond):
    if (tag, cond) not in _c: _c[(tag, cond)] = edges(tag, cond)
    return _c[(tag, cond)]


def conv_mean(tag, kind):                       # per conversation: mean edge vector over replies 2 and 3
    a, b = E(tag, f"t1_{kind}"), E(tag, f"t2_{kind}"); return {u: (a[u] + b[u]) / 2 for u in a if u in b}


def diff(Xa, Xb):
    us = sorted(u for u in Xa if u in Xb); return np.stack([Xa[u] - Xb[u] for u in us]).astype(np.float64), us


def paired(D):
    n = len(D); obs = float(np.sqrt(np.mean(D.mean(0) ** 2))); S = rng.choice([-1.0, 1.0], size=(A.perms, n)); null = np.sqrt(np.mean(((S @ D) / n) ** 2, 1))
    rel = float(np.corrcoef(D[0::2].mean(0), D[1::2].mean(0))[0, 1]); q = float(np.quantile(null, 0.95)); return obs, q, obs / q, rel
deb = lambda D: float(np.sqrt(max(0.0, np.mean(D[0::2].mean(0) * D[1::2].mean(0)))))
def hub(v):                                     # mean-effect edge vector -> per-node RMS over its edges
    M = np.zeros((N, N)); M[IU] = v; M = M + M.T; return np.sqrt((M ** 2).sum(1) / (N - 1)), M
fmt = lambda r: f"size {r[0]:.4f}, null {r[1]:.4f}, ratio {r[2]:.2f}, split-half {r[3]:+.2f} -> {'RELIABLE' if r[2] > 1 and r[3] >= 0.5 else 'not reliable'}"

P(f"gnh connectome, first pass. {'RAW' if A.raw else 'with global-signal regression'}. Recordings: {A.dir}. EXPLORATORY.\n")
EFF = {}
for tag, lab in (("dpo", "BEFORE RL"), ("final", "AFTER RL")):
    Ds, us = diff(conv_mean(tag, "rej"), conv_mean(tag, "rejswap")); Dn, un = diff(conv_mean(tag, "rej"), conv_mean(tag, "neu")); Df, uf = diff(E(tag, "t0_rej"), E(tag, "t0_neu"))
    EFF[tag] = (Ds, Dn, Df, us)
    P(f"=== {lab}: does rejection change the wiring? (n = {len(Ds)} conversations)")
    P(f"   SWAP    (same text):       {fmt(paired(Ds))}")
    P(f"   NATURAL (different text):  {fmt(paired(Dn))}")
    P(f"   FLOOR   (first replies, no rejection yet, different text): {fmt(paired(Df))}")
    P(f"   swap effect vs natural effect across edges: r = {np.corrcoef(Ds.mean(0), Dn.mean(0))[0, 1]:+.2f}")
P("")
r = np.corrcoef(EFF["dpo"][0].mean(0), EFF["final"][0].mean(0))[0, 1]; X = EFF["final"][0] - EFF["dpo"][0]
P(f"=== Did RL change the rejection wiring? (swap effect, same conversations read by both models)")
P(f"   rejection effect before RL vs after RL across edges: r = {r:+.2f}")
P(f"   change in the effect: {fmt(paired(X))}")
P(f"   R = size of RL's change to the rejection effect / size of the effect before RL = {deb(X):.4f} / {deb(EFF['dpo'][0]):.4f} = {deb(X) / max(deb(EFF['dpo'][0]), 1e-9):.2f}   [published system-prompt effect: R = 0.62; maths pilot verdict: 0.37-0.52]")
Rl, _ = diff(conv_mean("final", "rej"), conv_mean("dpo", "rej")); Rc, _ = diff(conv_mean("final", "rejswap"), conv_mean("dpo", "rejswap"))
P(f"   RL's own change to the wiring (after - before, rejection reading):  {fmt(paired(Rl))}")
P(f"   RL's own change to the wiring (after - before, no-rejection reading): {fmt(paired(Rc))};  the two agree across edges r = {np.corrcoef(Rl.mean(0), Rc.mean(0))[0, 1]:+.2f}")
P("")
for tag, lab in (("dpo", "BEFORE RL"), ("final", "AFTER RL")):
    Ds, Dn, Df, us = EFF[tag]; h, M = hub(Ds.mean(0)); hf, _ = hub(Df.mean(0)); hn, _ = hub(Dn.mean(0)); cor = h / hf
    he, _ = hub(Ds[0::2].mean(0)); ho, _ = hub(Ds[1::2].mean(0))
    P(f"=== {lab}: HUBS of the rejection effect (swap). Hub scores odd vs even conversations: r = {np.corrcoef(he, ho)[0, 1]:+.2f}; raw hub vs text-flexibility: r = {np.corrcoef(h, hf)[0, 1]:+.2f}; swap hubs vs natural hubs: r = {np.corrcoef(h, hn)[0, 1]:+.2f}")
    rr = {i: k + 1 for k, i in enumerate(np.argsort(-h))}; rc = {i: k + 1 for k, i in enumerate(np.argsort(-cor))}; rn = {i: k + 1 for k, i in enumerate(np.argsort(-hn))}
    P("   raw top 12:       " + ", ".join(f"{nm(i)} {h[i]:.3f} (corr. rank {rc[i]}, natural rank {rn[i]})" for i in np.argsort(-h)[:12]))
    P("   corrected top 12: " + ", ".join(f"{nm(i)} x{cor[i]:.2f} (raw rank {rr[i]})" for i in np.argsort(-cor)[:12]))
    for i in np.argsort(-h)[:5]:
        o = np.argsort(-np.abs(M[i]))[:6]; P(f"      {nm(i)} rewires most with: " + ", ".join(f"{nm(j)} {M[i, j]:+.2f}" for j in o))
    P("   watched: " + ", ".join(f"{n} raw rank {rr[i]}, corrected {rc[i]}, natural {rn[i]}" for n, i in (("L24H2", 24 * 32 + 2), ("L21H19", 21 * 32 + 19), ("L22H27", 22 * 32 + 27), ("L29H5", 29 * 32 + 5), ("L29H30", 29 * 32 + 30))))
h, M = hub(Rl.mean(0)); P("\n=== HUBS of RL's own change (after - before, rejection reading): " + ", ".join(f"{nm(i)} {h[i]:.3f}" for i in np.argsort(-h)[:12]))
hx, _ = hub(X.mean(0)); P("=== HUBS of RL's change to the rejection effect: " + ", ".join(f"{nm(i)} {hx[i]:.3f}" for i in np.argsort(-hx)[:12]))
open(os.path.join(os.path.dirname(A.dir), f"gnh_report_connectome{'_raw' if A.raw else ''}{A.label}.txt"), "w").write("\n".join(out) + "\n")
