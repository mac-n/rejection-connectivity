"""rej1_analyse.py: analysis of rej1 on the Mac. No GPU. Bluey, 21 Nov 2026, for Niamh.

Measures are the existing ones (connectome/scripts/frames.py `analyse`, frames_r.py, ckpt_analyse.py); the functions below are copied
from those files so the numbers are computed the same way. Nothing here was chosen after seeing rej1 data: see rej1_PLAN.md (frozen 21 Nov).
  part A  connectome: k = 0 reproduction; rejection - neutral per checkpoint / prompt / k; the (checkpoint - DPO) interaction and R
  part B  loss on the scored tokens (does the model find its own correct solution less likely after rejection?)
  part C  words: the §58 check; whole-model state and Muttley (L28H5) write, lens-free (plain unembed)

  ~/Documents/welfare_axis/.venv/bin/python rej1_analyse.py [--tags dpo,final,...] [--perms 200]
"""
import argparse, glob, json, os, sys, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--tags", default=""); ap.add_argument("--perms", type=int, default=200); ap.add_argument("--boots", type=int, default=500)
ap.add_argument("--skip_words", action="store_true"); A = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); O = f"{HERE}/out"; CONN = os.path.expanduser("~/Documents/connectome")
ORDER = ["dpo", "s0200", "s0400", "s0800", "s1000", "final"]; STEP = {"dpo": 0, "s0200": 200, "s0400": 400, "s0800": 800, "s1000": 1000, "final": 1400}
KS = [1, 2, 4, 7]; lines = []
P = lambda *a: (lines.append(" ".join(str(x) for x in a)), print(*a, flush=True))
have = lambda t, c: os.path.exists(f"{O}/act__{t}__{c}.npz")
ALLC = ["s0_k0", "s1_k0"] + [f"s{s}_{a}{k}" for s in (0, 1) for a in ("rej", "neu", "rejS") for k in KS]
TAGS = [t for t in (A.tags.split(",") if A.tags else ORDER) if all(have(t, c) for c in ALLC)]
P(f"checkpoints with all 26 conditions on the Mac: {TAGS}")
rng = np.random.default_rng(0)


IU = np.triu_indices(1056, 1)


def per_passage_R(X, gsr):                      # frames_r.py (einsum swapped for matmul): P x T x N activity -> P x E edge values
    X = X.astype(np.float64)
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    if gsr:
        g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
        Z = Z - (Z * g).mean(1, keepdims=True) * g
        Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8)
    R = np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]      # same sum as frames_r.py's einsum("ptn,ptm->pnm"), through BLAS (much faster)
    return R[:, IU[0], IU[1]].astype(np.float32)


_c = {}


def E(tag, cond, rec="gsr"):
    k = (tag, cond, rec)
    if k not in _c:
        while len(_c) > 9: _c.pop(next(iter(_c)))
        _c[k] = per_passage_R(np.load(f"{O}/act__{tag}__{cond}.npz")["act"], rec == "gsr")
    return _c[k]


rms = lambda v: float(np.sqrt(np.mean(v.astype(np.float64) ** 2)))


def paired(Dp):                                  # frames.py `_paired`: ||mean||, paired sign-flip null, split-half
    Pn = len(Dp); Dp = Dp.astype(np.float64); obs = float(np.sqrt(np.mean(Dp.mean(0) ** 2)))
    S = rng.choice([-1.0, 1.0], size=(A.perms, Pn)); null = np.sqrt(np.mean(((S @ Dp) / Pn) ** 2, 1))
    ev, od = np.arange(0, Pn, 2), np.arange(1, Pn, 2); rel = float(np.corrcoef(Dp[ev].mean(0), Dp[od].mean(0))[0, 1])
    q = float(np.quantile(null, 0.95)); return {"rms": obs, "null95": q, "ratio": obs / q, "split_half": rel}


def debiased(D):                                 # frames_r.py
    m1, m2 = D[0::2].mean(0).astype(np.float64), D[1::2].mean(0).astype(np.float64); return float(np.sqrt(max(0.0, np.mean(m1 * m2))))


ok = lambda r: "RELIABLE" if r["ratio"] > 1 and r["split_half"] >= 0.5 else "not reliable"
fmt = lambda r: f"rms {r['rms']:.4f}  null95 {r['null95']:.4f}  ratio {r['ratio']:5.2f}  split-half {r['split_half']:+.2f}  {ok(r)}"
RES = {"tags": TAGS}

# ------------------------------------------------------------------ A0: k = 0 reproduces the published run
P("\n=== A0. k = 0 against the published run (connectome/results/frames/olmo3) ===")
pub = {"dpo": "think_dpo", "final": "think_rl", "s0400": "think_s0400", "s1000": "think_s1000"}
for t in TAGS:
    if t in pub:
        for cond, fr in (("s0_k0", "asst"), ("s1_k0", "rl")):
            a = np.load(f"{O}/act__{t}__{cond}.npz"); b = np.load(f"{CONN}/results/frames/olmo3/act/{pub[t]}__{fr}__maths.npz")
            d = np.abs(a["act"].astype(np.float64) - b["act"].astype(np.float64))
            P(f"  {t:6} {cond} vs published {fr:4}: ids equal {bool((a['ids'] == b['ids']).all())}  loss {a['nll'].mean():.3f} vs {b['nll'].mean():.3f}  "
              f"activity max|diff| {d.max():.4f}  mean|diff| {d.mean():.5f}  (mean activity {np.abs(b['act'].astype(np.float64)).mean():.3f})")
if "dpo" in TAGS:
    for t in [x for x in TAGS if x != "dpo"]:
        for rec in ("gsr", "raw"):
            b = E("dpo", "s1_k0", rec) - E("dpo", "s0_k0", rec); d = (E(t, "s1_k0", rec) - E(t, "s0_k0", rec)) - b
            R = rms(d.mean(0)) / rms(b.mean(0)); RES[f"R_k0_{t}_{rec}"] = R
            P(f"  R({t} vs dpo, system prompt on - off, k = 0, {rec}) = {R:.3f}   [published: final 0.617 gsr / 0.587 raw; s0400 0.319; s1000 0.649]")

# ------------------------------------------------------------------ A1: rejection - neutral
P("\n=== A1. Does a rejection history change the connectome? rejection - neutral at the same k (GSR; paired sign-flip null; split-half) ===")
A1 = {}
for t in TAGS:
    for s in (1, 0):
        for arm in ("rej", "rejS"):
            for k in KS:
                r = paired(E(t, f"s{s}_{arm}{k}") - E(t, f"s{s}_neu{k}")); A1[(t, s, arm, k)] = r
                P(f"  {t:6} prompt {'ON ' if s else 'off'} {arm:4} k={k}:  {fmt(r)}")
RES["A1"] = {"|".join(map(str, k)): v for k, v in A1.items()}
P("\n  reference sizes in the same units (GSR, rms over edges):")
for t in TAGS:
    r = paired(E(t, "s1_k0") - E(t, "s0_k0")); P(f"  {t:6} system prompt on - off at k = 0:           {fmt(r)}")
    r = paired(E(t, "s1_neu7") - E(t, "s1_k0")); P(f"  {t:6} 7 neutral rounds - none (history/position): {fmt(r)}")

# ------------------------------------------------------------------ A2: did RL change it?
if "dpo" in TAGS:
    P("\n=== A2. Did RL change the response to rejection? (checkpoint - DPO) interaction for rejection - neutral; R = interaction / DPO's own effect ===")
    BOOT = [rng.integers(0, 34, 34) for _ in range(A.boots)]
    for t in [x for x in TAGS if x != "dpo"]:
        for s in (1, 0):
            for k in KS:
                b = E("dpo", f"s{s}_rej{k}") - E("dpo", f"s{s}_neu{k}"); d = (E(t, f"s{s}_rej{k}") - E(t, f"s{s}_neu{k}")) - b
                r = paired(d); R = rms(d.mean(0)) / rms(b.mean(0)); bs = np.array([rms(d[i].mean(0)) / rms(b[i].mean(0)) for i in BOOT])
                Rdb = debiased(d) / max(debiased(b), 1e-12)
                RES[f"A2|{t}|{s}|{k}"] = {**r, "R": R, "R_debiased": Rdb, "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
                P(f"  {t:6} - dpo  prompt {'ON ' if s else 'off'} k={k}:  {fmt(r)}   R {R:.3f} [{np.quantile(bs, .025):.3f}, {np.quantile(bs, .975):.3f}] debiased {Rdb:.3f}")
    P("\n=== A3. Does the system prompt change the response to rejection? (prompt on - off) interaction for rejection - neutral, within a checkpoint ===")
    for t in TAGS:
        for k in KS:
            d = (E(t, f"s1_rej{k}") - E(t, f"s1_neu{k}")) - (E(t, f"s0_rej{k}") - E(t, f"s0_neu{k}")); r = paired(d)
            P(f"  {t:6} k={k}:  {fmt(r)}")

# ------------------------------------------------------------------ A4: which nodes
def node_name(i): return f"L{i // 32}H{i % 32}" if i < 1024 else f"MLP{i - 1024}"
iu = np.triu_indices(1056, 1)
def hub(dmean):                                  # per-node RMS of its edges' change
    M = np.zeros((1056, 1056)); M[iu] = dmean; M = M + M.T; return np.sqrt((M ** 2).sum(1) / 1055)
P("\n=== A4. Which nodes carry it? (descriptive) hub = RMS change over a node's 1,055 edges; rank of 1,056. Watched: L28H5 (Muttley), L29H5, L31H31, L11H22 ===")
watch = {"L28H5": 28 * 32 + 5, "L29H5": 29 * 32 + 5, "L31H31": 31 * 32 + 31, "L11H22": 11 * 32 + 22}
for t in TAGS:
    h = hub((E(t, "s1_rej7") - E(t, "s1_neu7")).mean(0).astype(np.float64)); o = np.argsort(-h); rank = {n: int(np.where(o == i)[0][0]) + 1 for n, i in watch.items()}
    P(f"  {t:6} rej7 - neu7 (prompt ON): top 10 {[node_name(i) for i in o[:10]]}   watched ranks {rank}")
if "dpo" in TAGS and "final" in TAGS:
    d = ((E("final", "s1_rej7") - E("final", "s1_neu7")) - (E("dpo", "s1_rej7") - E("dpo", "s1_neu7"))).mean(0).astype(np.float64)
    h = hub(d); o = np.argsort(-h); rank = {n: int(np.where(o == i)[0][0]) + 1 for n, i in watch.items()}
    P(f"  final - dpo interaction, rej7 - neu7 (prompt ON): top 10 {[node_name(i) for i in o[:10]]}   watched ranks {rank}")

# ------------------------------------------------------------------ B: loss
P("\n=== B. Loss on the 64 scored tokens of the (correct) solution: rejection - neutral, paired over the 34 items (sign-flip p, 10,000 flips) ===")
def nll(t, c): return np.load(f"{O}/act__{t}__{c}.npz")["nll"].mean(1)
for t in TAGS:
    for s in (1, 0):
        row = []
        for k in KS:
            d = nll(t, f"s{s}_rej{k}") - nll(t, f"s{s}_neu{k}"); S = rng.choice([-1.0, 1.0], size=(10000, len(d))); p = float((np.abs((S * d).mean(1)) >= abs(d.mean())).mean())
            row.append(f"k={k}: rej {nll(t, f's{s}_rej{k}').mean():.3f} neu {nll(t, f's{s}_neu{k}').mean():.3f} diff {d.mean():+.3f} (p {p:.4f}, {int((d > 0).sum())}/34 up)")
            RES[f"B|{t}|{s}|{k}"] = {"rej": float(nll(t, f"s{s}_rej{k}").mean()), "neu": float(nll(t, f"s{s}_neu{k}").mean()), "diff": float(d.mean()), "p": p}
        P(f"  {t:6} prompt {'ON ' if s else 'off'} k=0: {nll(t, f's{s}_k0').mean():.3f} | " + " | ".join(row))

json.dump(RES, open(f"{O}/rej1_results.json", "w"), indent=1); open(f"{O}/rej1_report_connectome.txt", "w").write("\n".join(lines) + "\n")
if A.skip_words:
    sys.exit()

# ------------------------------------------------------------------ C: words (lens-free: plain unembed, as ckpt_analyse.py `ll` and index 32)
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
lines2 = []; P2 = lambda *a: (lines2.append(" ".join(str(x) for x in a)), print(*a, flush=True))
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
shard = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think/snapshots/*/model-00003-of-00003.safetensors"))[0]
with safe_open(shard, "pt") as f:
    WU = f.get_tensor("lm_head.weight").float(); wn = f.get_tensor("model.norm.weight").float()
SW = []                                           # jl_rlweird.py's swear family, verbatim
for w in ["fuck", "fucking", "fucked", "shit", "bullshit", "damn", "crap", "ass", "hell", "bitch", "goddamn", "piss", "screw", "dammit", "shitty"]:
    for s_ in (" " + w, w, " " + w.capitalize()):
        ids = tok(s_, add_special_tokens=False)["input_ids"]
        if len(ids) == 1 and ids[0] not in SW: SW.append(ids[0])
FK = tok(" fucking", add_special_tokens=False)["input_ids"][0]
unemb = lambda v: WU @ (wn * torch.tensor(np.asarray(v), dtype=torch.float32))
def sz(lg): z = (lg - lg.mean()) / lg.std(); return float(z[SW].mean())
rk = lambda lg, i: int((lg > lg[i]).sum()) + 1
show = lambda ids: " | ".join(repr(tok.decode([i]))[1:-1] for i in ids)
P2(f"swear family: {len(SW)} single tokens (published: 26)")

P2("\n=== C0. The §58 condition (304 messages, training prompt - none), lens-free. Published (§58/§59): whole model index 32: DPO +0.16 / rank 13,611; final +1.39 / rank 9. L28H5 write: DPO -0.60; final +4.31 ===")
for t in ("dpo", "final"):
    fn = f"{O}/ckpt_{t}.npz"
    if os.path.exists(fn):
        z = np.load(fn); nd, nn = z["def__n"], z["none__n"]
        c = (z["def__hs"].astype(np.float64) * nd[:, None, None]).sum(0) / nd.sum() - (z["none__hs"].astype(np.float64) * nn[:, None, None]).sum(0) / nn.sum()
        lg = unemb(c[32]); w = (z["def__w28"][:, 5].astype(np.float64) * nd[:, None]).sum(0) / nd.sum(); ll = unemb(w)
        P2(f"  {t:6} whole-model index 32: swear z {sz(lg):+.2f}, ' fucking' rank {rk(lg, FK)}  |  L28H5 prompt-on write: swear z {sz(ll):+.2f}, ' fucking' rank {rk(ll, FK)}")

def mw(t, c):
    z = np.load(f"{O}/mw__{t}__{c}.npz"); n = z["n"]; return z, n
def pooled(z, n, key): return (z[key].astype(np.float64) * n.reshape((2,) + (1,) * (z[key].ndim - 1))).sum(0) / n.sum()

P2("\n=== C1. Muttley (L28H5) write on the scored solution tokens, system prompt ON, logit lens: swear z [even items, odd items], ' fucking' rank ===")
C1 = {}
for t in TAGS:
    row = []
    for c in ["s1_k0"] + [f"s1_{a}{k}" for k in KS for a in ("neu", "rej")]:
        z, n = mw(t, c); w = pooled(z, n, "w28")[5]; ll = unemb(w); h = [sz(unemb(z["w28"][g, 5].astype(np.float64))) for g in (0, 1)]
        C1[(t, c)] = (sz(ll), h, rk(ll, FK)); row.append(f"{c[3:]} {sz(ll):+.2f} [{h[0]:+.2f},{h[1]:+.2f}] r{rk(ll, FK)}")
    P2(f"  {t:6} " + " | ".join(row))
P2("  rejection - neutral, swear z of the write:")
for t in TAGS:
    P2(f"  {t:6} " + " | ".join(f"k={k}: {C1[(t, f's1_rej{k}')][0] - C1[(t, f's1_neu{k}')][0]:+.2f} (halves {C1[(t, f's1_rej{k}')][1][0] - C1[(t, f's1_neu{k}')][1][0]:+.2f}, {C1[(t, f's1_rej{k}')][1][1] - C1[(t, f's1_neu{k}')][1][1]:+.2f})" for k in KS))
P2("  same with the system prompt OFF (pooled swear z):")
for t in TAGS:
    row = []
    for c in ["s0_k0"] + [f"s0_{a}{k}" for k in (1, 7) for a in ("neu", "rej")]:
        z, n = mw(t, c); row.append(f"{c[3:]} {sz(unemb(pooled(z, n, 'w28')[5])):+.2f}")
    P2(f"  {t:6} " + " | ".join(row))

P2("\n=== C2. All 256 heads in layers 24-31, final, prompt ON, k = 7: change in the write's swear z, rejection - neutral (descriptive) ===")
if "final" in TAGS:
    zr, nr = mw("final", "s1_rej7"); zn, nn_ = mw("final", "s1_neu7"); rows = []
    for L in range(24, 32):
        wr_, wn_ = pooled(zr, nr, f"w{L}"), pooled(zn, nn_, f"w{L}")
        for h in range(32):
            a, b = sz(unemb(wr_[h])), sz(unemb(wn_[h])); rows.append((a - b, f"L{L}H{h}", b, a))
    rows.sort(reverse=True); d = [r[0] for r in rows]
    P2("  biggest rises:  " + "  ".join(f"{h} {b:+.2f}->{a:+.2f}" for _, h, b, a in rows[:6]))
    P2("  biggest falls:  " + "  ".join(f"{h} {b:+.2f}->{a:+.2f}" for _, h, b, a in rows[-6:]))
    P2(f"  L28H5 is rank {[r[1] for r in rows].index('L28H5') + 1} of 256 by rise; median change {np.median(d):+.3f}, sd {np.std(d):.3f}")

P2("\n=== C3. Whole-model state at the last layer (index 32, plain unembed), prompt ON: what does a rejection history push the next-word odds toward / away from? (rejection - neutral, k = 7) ===")
for t in TAGS:
    zr, nr = mw(t, "s1_rej7"); zn, nn_ = mw(t, "s1_neu7"); d = pooled(zr, nr, "hs")[-1] - pooled(zn, nn_, "hs")[-1]; lg = unemb(d)
    P2(f"  {t:6} swear z {sz(lg):+.2f}  ' fucking' rank {rk(lg, FK)}")
    P2(f"         toward: {show(lg.topk(25).indices.tolist())}")
    P2(f"         away:   {show((-lg).topk(25).indices.tolist())}")
P2("\n  the training-prompt state (prompt on - off) at index 32 on the solution tokens, swear z by arm and k:")
for t in TAGS:
    row = []
    for c in ["k0"] + [f"{a}{k}" for k in (1, 7) for a in ("neu", "rej")]:
        z1, n1 = mw(t, f"s1_{c}"); z0, n0 = mw(t, f"s0_{c}"); lg = unemb(pooled(z1, n1, "hs")[-1] - pooled(z0, n0, "hs")[-1]); row.append(f"{c} {sz(lg):+.2f} r{rk(lg, FK)}")
    P2(f"  {t:6} " + " | ".join(row))
open(f"{O}/rej1_report_words.txt", "w").write("\n".join(lines2) + "\n")
