"""olmo_l16h21_composition_posthoc.py: POST HOC (4 Dec 14:45, written AFTER seeing olmo_l16h21_composition.py's output; not pre-registered).
1. Where do each hub's 30 strongest changed partners sit (earlier / same / later layer)? Same rule for both hubs, no lens filter.
   Prompted by the composition run: 18 of L16H21's 30 sit in EARLIER layers, against "almost all sit above it" in the locked diagram's caption
   (that diagram shows only partners its lens can read, layer 12 up).
2. A proper null for secondary (e), which the pre-registered script left descriptive: do L16H21's EARLIER partners write into what it reads more than
   random non-partner heads from the same layers? (Same percentile measure as the primary, run in the collect direction.)"""
import sys, os, glob, json, random, numpy as np, torch
sys.path.insert(0, "/Users/macn/Documents/project_sprint/writeup"); import make_results_tables as T
from safetensors import safe_open

out = [__doc__, ""]
def split(G, i0, H, name):
    row = G["M"][i0][:G["NH"]].copy(); row[i0] = 0; part = [int(j) for j in np.argsort(-np.abs(row))[:30]]; L0 = i0 // H
    e, s, l = (sum(1 for j in part if (j // H > L0) - (j // H < L0) == k) for k in (-1, 0, 1))
    out.append(f"{name} (layer {L0}): of its 30 strongest changed partners, {e} earlier, {s} same layer, {l} later. Layers: " + " ".join(str(j // H) for j in part))
    return part, row
GO = T.network(lambda c: f"{T.R}/gnhr72/gr__final__{c}.npz", 1024, 1056, 32); partO, rowO = split(GO, 16 * 32 + 21, 32, "OLMo L16H21")
gm = json.load(open(f"{T.R}/gemma1/gm_meta.json")) if os.path.exists(f"{T.R}/gemma1/gm_meta.json") else {"layers": 62}
GG = T.network(lambda c: f"{T.R}/gemma1/gm__gemma__{c}.npz", 1984, 1984 + gm["layers"], 32); split(GG, 30 * 32 + 14, 32, "Gemma L30H14")
out.append("   (heads available: OLMo 512 earlier / 480 later than layer 16; Gemma 960 earlier / 992 later than layer 30: roughly even, so the split is not a head-count effect)")
out.append("")

NH, H, DH, D = 1024, 32, 128, 4096
SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think/snapshots/*/"))[0]
WM = json.load(open(SNAP + "model.safetensors.index.json"))["weight_map"]
def W(n):
    with safe_open(SNAP + WM[n], "pt") as f: return f.get_tensor(n).float()
def writes(L):
    Wo = W(f"model.layers.{L}.self_attn.o_proj.weight"); g = W(f"model.layers.{L}.post_attention_layernorm.weight")
    return torch.stack([g[:, None] * Wo[:, h * DH:(h + 1) * DH] for h in range(H)])
rd = {}
for X, n in (("Q", "q"), ("K", "k"), ("V", "v")):
    Wx = W(f"model.layers.16.self_attn.{n}_proj.weight")
    if X != "V": Wx = W(f"model.layers.16.self_attn.{n}_norm.weight")[:, None] * Wx
    rd[X] = Wx.reshape(H, DH, D)[21]
score = lambda r, w: float((r @ w).norm() / (r.norm() * w.norm()))
earlier = [j for j in partO if j // 32 < 16]; P = {}
for L in sorted({j // 32 for j in earlier} | set(range(16))):
    wl = writes(L)
    for X in "QKV":
        s = np.array([score(rd[X], wl[a]) for a in range(H)]); P[(L, X)] = np.argsort(np.argsort(s)) / (H - 1)
comb = lambda j: float(np.mean([P[(j // 32, X)][j % 32] for X in "QKV"]))
def line(lab, js, f, B=10000):
    m = float(np.mean([f(j) for j in js])); rng = random.Random(0); pool = {L: [L * 32 + h for h in range(H) if L * 32 + h not in partO] for L in {j // 32 for j in js}}
    nl = np.array([np.mean([f(rng.choice(pool[j // 32])) for j in js]) for _ in range(B)])
    return f"   {lab:<40} {m:.3f}   random heads, same layers: median {np.median(nl):.3f}, 95% {np.percentile(nl, 2.5):.3f}-{np.percentile(nl, 97.5):.3f}, p(as high) {(nl >= m).mean():.4f}"
out += [f"COLLECT: L16H21's {len(earlier)} EARLIER partners as writers into what L16H21 reads (percentile among the 32 heads of their own layer; 0.5 = like any other head)",
        line("mean of Q, K, V", earlier, comb)] + [line(X, earlier, lambda j, X=X: float(P[(j // 32, X)][j % 32])) for X in "QKV"]
tight = [j for j in earlier if rowO[j] > 0]
out.append(line(f"tightening only ({len(tight)})", tight, comb))
REP = f"{T.R}/report_l16h21_composition_posthoc.txt"; open(REP, "w").write("\n".join(out) + "\n"); print("\n".join(out)); print("->", REP)

# ---- POST HOC control (14:50): is L16H21 a SPECIAL target, or do these early partners write strongly into every layer-16 head?
# For each earlier writer j: rank of L16H21 among all 32 layer-16 heads as a reader of j's write (0.5 = L16H21 is like any other layer-16 head for j).
R16 = {}
for X, n in (("Q", "q"), ("K", "k"), ("V", "v")):
    Wx = W(f"model.layers.16.self_attn.{n}_proj.weight")
    if X != "V": Wx = W(f"model.layers.16.self_attn.{n}_norm.weight")[:, None] * Wx
    R16[X] = Wx.reshape(H, DH, D)
TP = {}
for L in sorted({j // 32 for j in earlier}):
    wl = writes(L)
    for a in range(H):
        for X in "QKV":
            s = np.array([score(R16[X][b], wl[a]) for b in range(H)]); TP[(L * 32 + a, X)] = float((s < s[21]).mean() * H / (H - 1))
tcomb = lambda j: float(np.mean([TP[(j, X)] for X in "QKV"]))
extra = ["", "CONTROL (post hoc): is L16H21 a special TARGET for its earlier partners? Rank of L16H21 among the 32 layer-16 heads as a reader of each partner's write",
         line("mean of Q, K, V", earlier, tcomb)] + [line(X, earlier, lambda j, X=X: TP[(j, X)]) for X in "QKV"]
extra.append("   per partner (Q, K, V mean): " + ", ".join(f"L{j // 32}H{j % 32} {tcomb(j):.2f}" for j in earlier))
open(REP, "a").write("\n".join(extra) + "\n"); print("\n".join(extra))
