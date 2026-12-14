"""sae_read_heads.py: read what Gemma heads write under rejection through a Gemma Scope 2 residual SAE with Neuronpedia labels. Niamh, 15:04: "try the gemma scope SAEs on L28H15".
# DEVIATION, told to Niamh at 15:06: the proper way is to record the head's raw output and ENCODE it with an SAE. Here, on the laptop: the head's saved mean write (what it adds to
#   the residual stream, after Gemma's post-attention norm) is projected on the ENCODER directions of the layer-31 residual SAE (google/gemma-scope-2-27b-it,
#   resid_post/layer_31_width_65k_l0_medium = Neuronpedia's 31-gemmascope-2-res-65k, trained on lmsys + oasst1 chat). Because the residual stream is a sum, w_enc . write is exactly
#   how much this head's write adds to each feature's input at layer 31, IF the write is carried up unchanged from layer 28 to 31 (the direct path). It says which features the
#   write PUSHES, scaled by each feature's firing threshold; it does not say which features actually fire (that needs the whole residual, i.e. a GPU run).
# Shift = mean write after rejection lines minus after neutral lines, replies 2 and 3, 70 conversations; odd/even halves for agreement.
  python sae_read_heads.py L28H15 L28H6 L30H14"""
import sys, os, json, time, urllib.request, numpy as np
from safetensors import safe_open
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; SL = int(os.environ.get("SAE_LAYER", "31")); SAE = f"{R}/gemmascope/L{SL}_res_65k_medium.safetensors"; SRC = f"{SL}-gemmascope-2-res-65k"; CACHE = f"{R}/gemmascope/np_labels_{SRC}.json"
H = 32; idx = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
with safe_open(SAE, "np") as f: W = f.get_tensor("w_enc").astype(np.float32); th = f.get_tensor("threshold").astype(np.float32)
lab = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
def label(fid):
    if str(fid) not in lab:
        try:
            with urllib.request.urlopen(f"https://www.neuronpedia.org/api/feature/gemma-3-27b-it/{SRC}/{fid}", timeout=30) as r: d = json.load(r)
            ex = [e.get("description", "") for e in d.get("explanations", []) if e.get("description")]; lab[str(fid)] = (ex[0] if ex else "(no label)")[:110]
        except Exception as e: lab[str(fid)] = f"(label fetch failed: {type(e).__name__})"
        time.sleep(0.3)
    return lab[str(fid)]
def writes(cond):
    num = 0; den = 0
    for t in ("t1", "t2"):
        z = np.load(f"{R}/gemma1/gm__gemma__{t}_{cond}.npz", allow_pickle=True); n = z["npar"].astype(np.float64); num = num + z["wmean"].astype(np.float64) * n[:, None, None]; den = den + n
    return num, den                                                        # per parity sums and counts
SR, nR = writes("rej"); SS, nS = writes("rejswap")
for s in sys.argv[1:]:
    i = idx(s); par = [(SR[p, i] / nR[p] - SS[p, i] / nS[p]) for p in (0, 1)]; shift = (SR[:, i].sum(0) / nR.sum()) - (SS[:, i].sum(0) / nS.sum()); base = SS[:, i].sum(0) / nS.sum()
    d = (shift @ W) / th; dp = [(v @ W) / th for v in par]; b = (base @ W) / th; r = np.corrcoef(dp[0], dp[1])[0, 1]
    print(f"\n=== {s}: its write shift under rejection, read at layer {SL} (push on each feature, as a fraction of that feature's firing threshold). Odd/even agreement over all 65,536 features: r = {r:+.2f}")
    print("   PUSHES TOWARD:")
    for k in np.argsort(-d)[:12]: print(f"     f{k:<6} {d[k]:+.3f}  [{dp[0][k]:+.3f}/{dp[1][k]:+.3f}]  {label(k)}")
    print("   PUSHES AWAY FROM:")
    for k in np.argsort(d)[:6]: print(f"     f{k:<6} {d[k]:+.3f}  [{dp[0][k]:+.3f}/{dp[1][k]:+.3f}]  {label(k)}")
    print("   WHAT IT USUALLY WRITES (after neutral lines), strongest pushes:")
    for k in np.argsort(-b)[:6]: print(f"     f{k:<6} {b[k]:+.3f}  {label(k)}")
json.dump(lab, open(CACHE, "w"), indent=0)
