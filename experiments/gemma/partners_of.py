"""partners_of.py HEAD [HEAD...]: in Gemma, which heads a given head's links change most with under rejection (her method: the SWAP rejection effect, replies 2 and 3,
70 conversations), with odd/even agreement, plus what each partner looks at and writes (plain unembed). Also who it moves with most at all (neutral reading). Mac only. EXPLORATORY."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gemma1"; gm = json.load(open(f"{R}/gm_meta.json")); NL, H = gm["layers"], gm["heads"]; NH = NL * H; N = NH + NL
nm = lambda i: f"L{i // H}H{i % H}" if i < NH else f"MLP{i - NH}"; idx = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
FULL = {i for i, t in enumerate(gm["layer_types"]) if t == "full_attention"}
def load(c):
    z = np.load(f"{R}/gm__gemma__{c}.npz", allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0; return z, {str(u): a[k] for k, u in enumerate(z["units"])}
E, A = {}, {}
for c in ("t1_rej", "t2_rej", "t1_rejswap", "t2_rejswap"):
    z, a = load(c); E[c] = {u: cc.edges(x) for u, x in a.items()}; A[c] = z["attn"].astype(np.float32).mean(0)
us = sorted(set(E["t1_rej"]) & set(E["t2_rej"]) & set(E["t1_rejswap"]) & set(E["t2_rejswap"]))
D = np.stack([(E["t1_rej"][u] + E["t2_rej"][u]) / 2 - (E["t1_rejswap"][u] + E["t2_rejswap"][u]) / 2 for u in us]); B0 = np.stack([(E["t1_rejswap"][u] + E["t2_rejswap"][u]) / 2 for u in us])
h, M = cc.hub(D.mean(0), N); _, Me = cc.hub(D[0::2].mean(0), N); _, Mo = cc.hub(D[1::2].mean(0), N); _, Mb = cc.hub(B0.mean(0), N); rk = {i: k + 1 for k, i in enumerate(np.argsort(-h))}
AR, AS = (A["t1_rej"] + A["t2_rej"]) / 2, (A["t1_rejswap"] + A["t2_rejswap"]) / 2
KN = {1: "first question", 2: "earlier answers", 3: "earlier follow-ups", 4: "LATEST follow-up", 5: "its own reply", 6: "template"}
W = json.load(open(f"{R}/gm_words.json"))["words"]["t2_rej-t2_rejswap"]; fm = lambda t: " ".join((repr(x)[1:-1].strip() or "_") for x in t[:10])
for s in sys.argv[1:]:
    i = idx(s); print(f"\n=== {s}: hub rank {rk[i]} of {N} for the rejection effect (score {h[i]:.4f}); {'sees the whole conversation' if i // H in FULL else 'sees the last 1,024 tokens'}")
    print(f"    looks at (rejection; neutral where different): " + ", ".join(f"{KN[k]} {AR[i, k]:.2f}" + (f" ({AS[i, k]:.2f})" if abs(AR[i, k] - AS[i, k]) >= 0.01 else "") for k in KN))
    print(f"    writes under rejection, reply 3 (size {100 * W['size_rel'][i]:.0f}%, odd/even {W['odd_even_cos'][i]:+.2f}): toward {fm(W['toward'][i])} | away {fm(W['away'][i])}")
    print(f"  links that change most under rejection (+ = move together MORE), [odd / even conversations]:")
    for j in np.argsort(-np.abs(M[i]))[:15]:
        line = f"    {nm(j):8} {M[i, j]:+.2f} [{Me[i, j]:+.2f}/{Mo[i, j]:+.2f}]  normally r {Mb[i, j]:+.2f}; hub rank {rk[j]:4}"
        if j < NH: line += f"; LATEST follow-up {AR[j, 4]:.2f} ({AS[j, 4]:.2f}); writes ({100 * W['size_rel'][j]:.0f}%, {W['odd_even_cos'][j]:+.2f}) toward {fm(W['toward'][j])}"
        print(line)
    print(f"  share of its 50 strongest changed links that move together MORE: {np.mean(M[i][np.argsort(-np.abs(M[i]))[:50]] > 0):.0%}; its 50 strongest: below its layer {sum(j // H < i // H for j in np.argsort(-np.abs(M[i]))[:50])}, above {sum(j // H > i // H for j in np.argsort(-np.abs(M[i]))[:50])}")
    print(f"  who it moves with most at all (neutral reading): " + ", ".join(f"{nm(j)} {Mb[i, j]:+.2f}" for j in np.argsort(-Mb[i])[:8]))
    tops = ["L30H14", "L50H1", "L51H10", "L28H27", "L41H21"]; print("  its links to the top 5 rejection hubs: " + ", ".join(f"{t} {M[i, idx(t)]:+.2f}" for t in tops))
