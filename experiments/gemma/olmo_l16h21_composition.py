"""olmo_l16h21_composition.py: COULD OLMo's rejection hub L16H21 feed the heads it moves with? A weights-only check (test 1). Niamh 14:23 4 Dec: "can we test the
collecting information/feeding information hypotheses"; 14:26 "yeah pls x" to test 1 on OLMo first. POST-FREEZE (LessWrong material). EXPLORATORY. Mac only.

⚠️ NOT her connectome method: this is the standard "composition score" (Elhage et al. 2021, A Mathematical Framework for Transformer Circuits). It asks whether
head A's output lands in the part of the residual stream head B reads (its queries Q, keys K or values V). It says COULD, not DOES, and it cannot see rejection
(weights are the same in every condition). The DOES test is a knock-out that records the heads (test 2, needs a GPU).

Partners (rule fixed before data, the project's usual one): L16H21's 30 strongest changed links to other heads (|change| under rejection, as in
make_results_tables.partners). Partners in LATER layers could be fed by it directly (broadcast); EARLIER ones could feed it (collect); same layer: no direct path.

OLMo 3 7B Think (after RL) is post-norm: a layer's attention output goes through post_attention_layernorm (RMS, weight g) before joining the residual stream,
and the next layers read the raw stream (no input norm); q and k pass q_norm / k_norm (RMS over all heads, weights) then RoPE (a rotation: does not change the score).
Effective write of head a: diag(g_post) W_O[:, a]. Effective read of head b: diag(g_q[b]) W_Q[b] (same for K; V has no norm).
score(a -> b, X) = ||read_X(b) @ write(a)||_F / (||read_X(b)||_F ||write(a)||_F).   Direct path only (ignores the MLPs and other heads in between).

MEASURES AND PREDICTION (written 14:35 4 Dec, BEFORE running):
 Primary: for each LATER-layer partner b, its percentile among the 32 heads of its own layer as a reader of L16H21's write (mean of the Q, K, V percentiles).
   Mean over those partners; null = random non-partner heads drawn from the same layers (10,000 draws). 0.5 = no different from other heads.
 Secondary: (a) Q, K, V separately; (b) L16H21's percentile among the 32 layer-16 heads as a WRITER into each later partner; (c) tightening vs loosening partners;
   (d) over ALL later-layer heads, Spearman of |link change with L16H21| vs composition; (e) the EARLIER partners as writers into L16H21 (collect), descriptive.
 PREDICTION: if L16H21 broadcasts to the heads it moves with, its later-layer partners read its write more than other heads in their layers (primary above 0.5, outside
 the random range). Bluey's guess: a little above 0.5 (about 0.55-0.6) and inside the random range, i.e. NOT supported: co-movement can come from shared inputs, and
 weight-only scores in a 7B model are noisy. If anything shows, V rather than Q or K.
"""
import sys, os, glob, json, random, numpy as np, torch
sys.path.insert(0, "/Users/macn/Documents/project_sprint/writeup"); import make_results_tables as T
from safetensors import safe_open
from scipy.stats import spearmanr

NH, H, DH, D = 1024, 32, 128, 4096
nm = lambda i: f"L{i // 32}H{i % 32}"
path = lambda c: f"{T.R}/gnhr72/gr__final__{c}.npz"; G = T.network(path, NH, 1056, 32); i0 = 16 * 32 + 21; row = G["M"][i0][:NH].copy(); row[i0] = 0
part = [int(j) for j in np.argsort(-np.abs(row))[:30]]
later = [j for j in part if j // 32 > 16]; same = [j for j in part if j // 32 == 16]; earlier = [j for j in part if j // 32 < 16]
out = [__doc__.split("MEASURES")[0].strip(), "",
       f"L16H21's 30 strongest changed partners: {len(later)} in later layers, {len(same)} in layer 16 (no direct path), {len(earlier)} in earlier layers.",
       "   " + ", ".join(f"{nm(j)} {row[j]:+.2f}" for j in part), ""]

SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think/snapshots/*/"))[0]
WM = json.load(open(SNAP + "model.safetensors.index.json"))["weight_map"]
def W(name):
    with safe_open(SNAP + WM[name], "pt") as f: return f.get_tensor(name).float()
def writes(L):                                     # (H, D, DH): effective write of each head in layer L
    Wo = W(f"model.layers.{L}.self_attn.o_proj.weight"); g = W(f"model.layers.{L}.post_attention_layernorm.weight")
    return torch.stack([g[:, None] * Wo[:, h * DH:(h + 1) * DH] for h in range(H)])
def reads(L):                                      # dict X -> (H, DH, D): effective read of each head in layer L
    r = {}
    for X, n in (("Q", "q"), ("K", "k"), ("V", "v")):
        Wx = W(f"model.layers.{L}.self_attn.{n}_proj.weight")
        if X != "V": Wx = W(f"model.layers.{L}.self_attn.{n}_norm.weight")[:, None] * Wx
        r[X] = Wx.reshape(H, DH, D)
    return r
def score(rd, wr):                                 # rd (..., DH, D), wr (D, DH) -> composition score per reader
    return (rd @ wr).flatten(-2).norm(dim=-1) / (rd.flatten(-2).norm(dim=-1) * wr.norm())

w16 = writes(16); hubw = w16[21]
S = {}                                             # S[(L, X)] = scores of all 32 heads of layer L as readers of L16H21's write
WP = {}                                            # writer percentile of L16H21 among layer-16 heads, per later partner and X
for L in range(17, 32):
    rd = reads(L)
    for X in "QKV":
        S[(L, X)] = score(rd[X], hubw).numpy()
        for j in [j for j in later if j // 32 == L]:
            allw = torch.stack([score(rd[X][j % 32], w16[a]) for a in range(H)]).numpy(); WP[(j, X)] = float((allw < allw[21]).mean() * H / (H - 1))
pct = lambda L, X: np.argsort(np.argsort(S[(L, X)])) / (H - 1)     # 0 = lowest reader in its layer, 1 = highest
P = {(L, X): pct(L, X) for L in range(17, 32) for X in "QKV"}
comb = lambda j: float(np.mean([P[(j // 32, X)][j % 32] for X in "QKV"]))
one = lambda j, X: float(P[(j // 32, X)][j % 32])

def null(js, f, B=10000, seed=0):
    rng = random.Random(seed); pool = {L: [L * 32 + h for h in range(H) if L * 32 + h not in part] for L in {j // 32 for j in js}}
    return np.array([np.mean([f(rng.choice(pool[j // 32])) for j in js]) for _ in range(B)])
def line(lab, js, f):
    m = float(np.mean([f(j) for j in js])); nl = null(js, f); p = float((nl >= m).mean())
    return f"   {lab:<44} {m:.3f}   random heads, same layers: median {np.median(nl):.3f}, 95% {np.percentile(nl, 2.5):.3f}-{np.percentile(nl, 97.5):.3f}, p(as high) {p:.3f}"

out += ["PRIMARY: later-layer partners as readers of L16H21's write (percentile in own layer; 0.5 = like any other head)",
        line(f"mean of Q, K, V ({len(later)} partners)", later, comb), ""]
out += ["SECONDARY (a): Q, K, V separately"] + [line(X, later, lambda j, X=X: one(j, X)) for X in "QKV"] + [""]
out += ["SECONDARY (b): L16H21's percentile among the 32 layer-16 heads as a WRITER into each later partner (0.5 = like any other layer-16 head)"]
for X in "QKV": out.append(f"   {X}: mean {np.mean([WP[(j, X)] for j in later]):.3f}   (" + ", ".join(f"{nm(j)} {WP[(j, X)]:.2f}" for j in later) + ")")
tight = [j for j in later if row[j] > 0]; loose = [j for j in later if row[j] < 0]
out += ["", "SECONDARY (c): tightening vs loosening later partners (mean of Q, K, V percentiles)",
        line(f"tightening ({len(tight)})", tight, comb) if tight else "   tightening: none", line(f"loosening ({len(loose)})", loose, comb) if loose else "   loosening: none"]
allj = [L * 32 + h for L in range(17, 32) for h in range(H)]
for X in "QKV":
    r, p = spearmanr([abs(row[j]) for j in allj], [S[(j // 32, X)][j % 32] for j in allj])
    out.append(f"SECONDARY (d) {X}: over all {len(allj)} later-layer heads, Spearman(|link change with L16H21|, composition) {r:+.3f} (p {p:.2g})")
out += ["", "Per later partner: link change, layer, reader percentile Q / K / V"]
for j in sorted(later, key=lambda j: -abs(row[j])): out.append(f"   {nm(j):7} {row[j]:+.2f}   Q {one(j, 'Q'):.2f}  K {one(j, 'K'):.2f}  V {one(j, 'V'):.2f}")

out += ["", "SECONDARY (e), collect: EARLIER partners as WRITERS into L16H21 (percentile among the 32 heads of their layer; descriptive)"]
rd16 = reads(16)
for j in earlier:
    wl = writes(j // 32)
    ps = {X: (lambda s: float((s < s[j % 32]).mean() * H / (H - 1)))(torch.stack([score(rd16[X][21], wl[a]) for a in range(H)]).numpy()) for X in "QKV"}
    out.append(f"   {nm(j):7} {row[j]:+.2f}   Q {ps['Q']:.2f}  K {ps['K']:.2f}  V {ps['V']:.2f}")
REP = f"{T.R}/report_l16h21_composition.txt"; open(REP, "w").write("\n".join(out) + "\n"); print("\n".join(out)); print("->", REP)
