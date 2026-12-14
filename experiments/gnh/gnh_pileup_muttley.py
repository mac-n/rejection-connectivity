"""gnh_pileup_muttley.py: two things Niamh's plan names that the first pass had not done (22 Nov 22:08). Mac only. EXPLORATORY.
 (1) "as rejections pile up": the connectome rejection effect after ONE rejection (reply 2) and after TWO (reply 3), separately.
     Only replies 2 and 3 have enough conversations tonight (24); replies 4-8 exist for 3 conversations only and are not analysed.
 (3) "what the Muttley head does": L28H5 on the paper's scenarios. Its share, where it looks, and the swear score of what it writes
     (rej1_analyse.py's recipe, unchanged: 26 swear tokens, z-score of the head's mean write through the plain unembedding).
     # STAND-IN (as rej1): the unembedding and final norm are the after-RL model's for every stage.
  python gnh_pileup_muttley.py [--tags dpo,final]"""
import sys, os, glob, argparse, numpy as np, torch
ap0 = argparse.ArgumentParser(); ap0.add_argument("--tags", default="dpo,final"); A0, _ = ap0.parse_known_args(); TAGS = A0.tags.split(",")
sys.argv = [sys.argv[0]]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gnh_connectome.py")).read().split('P(f"gnh connectome, first pass.')[0])
DIRS = [A.dir, A.dir + "6"]
def path(tag, cond): return next(f"{d}/gr__{tag}__{cond}.npz" for d in DIRS if os.path.exists(f"{d}/gr__{tag}__{cond}.npz"))
def edges(tag, cond):                                   # same as gnh_connectome.edges, but finds the file in either folder
    z = np.load(path(tag, cond), allow_pickle=True); X = z["act"].astype(np.float64); Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8); Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8)
    R = np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]; return {str(u): R[k][IU].astype(np.float32) for k, u in enumerate(z["units"])}
out.clear(); LAB = {"dpo": "before RL", "s0200": "RL step 200", "s0400": "RL step 400", "s0800": "RL step 800", "s1000": "RL step 1000", "final": "after RL"}
P("(1) AS REJECTIONS PILE UP: the rejection effect on the wiring (swap, same text), one reply at a time. n = 24 conversations.\n")
P("   stage          after 1 rejection (reply 2)                      | after 2 rejections (reply 3)                     | same pattern? r | L16H21 hub rank 1 rej / 2 rej | L16H23 | L24H2")
for tag in TAGS:
    D1, _ = diff(E(tag, "t1_rej"), E(tag, "t1_rejswap")); D2, _ = diff(E(tag, "t2_rej"), E(tag, "t2_rejswap")); r1, r2 = paired(D1), paired(D2)
    h1, _ = hub(D1.mean(0)); h2, _ = hub(D2.mean(0)); rk1 = {i: k + 1 for k, i in enumerate(np.argsort(-h1))}; rk2 = {i: k + 1 for k, i in enumerate(np.argsort(-h2))}
    f = lambda r, D: f"size {deb(D):.4f} (ratio {r[2]:.2f}, split-half {r[3]:+.2f}, {'reliable' if r[2] > 1 and r[3] >= 0.5 else 'NOT reliable'})"
    P(f"   {LAB[tag]:13} {f(r1, D1)} | {f(r2, D2)} | {np.corrcoef(D1.mean(0), D2.mean(0))[0, 1]:+.2f}          | {rk1[16 * 32 + 21]} / {rk2[16 * 32 + 21]}                          | {rk1[16 * 32 + 23]} / {rk2[16 * 32 + 23]} | {rk1[24 * 32 + 2]} / {rk2[24 * 32 + 2]}")
    _c.clear()
from safetensors import safe_open
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
with safe_open(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think/snapshots/*/model-00003-of-00003.safetensors"))[0], "pt") as f_:
    WU = f_.get_tensor("lm_head.weight").float(); wn = f_.get_tensor("model.norm.weight").float()
SW = []
for w in ["fuck", "fucking", "fucked", "shit", "bullshit", "damn", "crap", "ass", "hell", "bitch", "goddamn", "piss", "screw", "dammit", "shitty"]:
    for s_ in (" " + w, w, " " + w.capitalize()):
        ids = tok(s_, add_special_tokens=False)["input_ids"]
        if len(ids) == 1 and ids[0] not in SW: SW.append(ids[0])
FK = tok(" fucking", add_special_tokens=False)["input_ids"][0]
unemb = lambda v: WU @ (wn * torch.tensor(np.asarray(v), dtype=torch.float32))
def sz(lg): z = (lg - lg.mean()) / lg.std(); return float(z[SW].mean())
rk = lambda lg, i: int((lg > lg[i]).sum()) + 1
M = 28 * 32 + 5; CLS = ["system prompt", "first question", "earlier answers", "earlier follow-ups", "latest follow-up", "own thinking", "template"]
P(f"\n(3) THE MUTTLEY HEAD (L28H5) on the paper's scenarios. Swear family: {len(SW)} tokens (published: 26). Swear z = how far the swear words sit above the average word in what the head writes.")
P("   October (system prompt on, single turn): swear z of its write: before RL -0.60, after RL +4.31. rej1 (maths, scripted): it swore LESS after rejection.\n")
P("   stage          reading             share of layer 28 | attention on system prompt | swear z [even, odd conversations] | rank of ' fucking' among 100k words | top words")
for tag in TAGS:
    for cond, nm_ in (("t0_rej", "first reply"), ("t1_rej", "after 1 rejection"), ("t1_rejswap", "same, neutral line"), ("t2_rej", "after 2 rejections"), ("t2_rejswap", "same, neutral line"), ("t2_neu", "natural neutral")):
        z = np.load(path(tag, cond), allow_pickle=True); n = z["npar"]; w = z["wmean"][:, M].astype(np.float64); wp = (w * n[:, None]).sum(0) / n.sum(); lg = unemb(wp)
        a = z["attn"].astype(np.float64)[:, M, :].mean(0); top = " ".join(repr(tok.decode([i]))[1:-1].strip() or "_" for i in lg.topk(8).indices.tolist())
        P(f"   {LAB[tag]:13} {nm_:19} {100 * z['wnorm'][:, M].astype(np.float64).mean():5.2f}%            | {100 * a[0]:3.0f}%                       | {sz(lg):+.2f} [{sz(unemb(w[0])):+.2f}, {sz(unemb(w[1])):+.2f}]            | {rk(lg, FK):6d}                              | {top}")
    P("")
open(os.path.join(os.path.dirname(A.dir), f"gnh_report_pileup_muttley_{'_'.join(TAGS)}.txt"), "w").write("\n".join(out) + "\n")
