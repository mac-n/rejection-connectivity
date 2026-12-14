"""peek_olmo_head.py: Niamh 20:33 "yes peek at L3H28" (OLMo after RL, #3 hub, layer 3, unreadable by the lens). Where it looks, how sharply, which tokens it is loud on,
and who it moves with. Bluey, 3 Dec 2026. EXPLORATORY, post-freeze.   python peek_olmo_head.py L3H28"""
import sys, json, collections, numpy as np
from transformers import AutoTokenizer
R = "/Users/macn/Documents/project_sprint/experiments"; S = sys.argv[1] if len(sys.argv) > 1 else "L3H28"; H = 32; L, h = int(S[1:].split("H")[0]), int(S.split("H")[1]); k = L * H + h
KIND = ["system", "first question", "earlier answers", "earlier rejection/neutral lines", "LATEST line", "own thinking", "template", "probe"]
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); U = json.load(open(f"{R}/gnh/units/units_r72.json"))
out = []; P = lambda s="": (print(s, flush=True), out.append(s))
P(f"PEEK AT OLMo {S} (after RL). EXPLORATORY, post-freeze. Scored tokens = 64 tokens of OLMo's own thinking, replies 2-3.")
Z = {c: np.load(f"{R}/rej2/out/gnhr72/gr__final__{c}.npz", allow_pickle=True) for c in ("t1_rej", "t1_rejswap", "t2_rej", "t2_rejswap")}
P("   where it looks (share of attention from its scored tokens), after REJECTION lines / after NEUTRAL lines; layer-3 average in brackets:")
for j, name in enumerate(KIND[:7]):
    a = np.mean([Z[c]["attn"][:, k, j].mean() for c in ("t1_rej", "t2_rej")]); b = np.mean([Z[c]["attn"][:, k, j].mean() for c in ("t1_rejswap", "t2_rejswap")])
    lay = np.mean([Z[c]["attn"][:, L * H:(L + 1) * H, j].mean() for c in ("t1_rej", "t2_rej")])
    P(f"      {name:32} {a:6.1%} / {b:6.1%}   ({lay:5.1%})")
ent = np.mean([Z[c]["attn"][:, k, 8].mean() for c in Z]); mx = np.mean([Z[c]["attn"][:, k, 9].mean() for c in Z]); lent = np.mean([Z[c]["attn"][:, L * H:(L + 1) * H, 8].mean() for c in Z])
P(f"   sharpness: biggest single attention weight {mx:.2f} on average; entropy {ent:.2f} (layer-3 heads average {lent:.2f}; lower = sharper)")
# loudest tokens: z-score its activity within each reply, pool by token
zt = collections.defaultdict(list); chg = collections.defaultdict(list)
for t in ("t1", "t2"):
    A, B = Z[f"{t}_rej"], Z[f"{t}_rejswap"]; ub = {str(u): q for q, u in enumerate(B["units"])}; uu = {u["name"]: u for u in U[f"{t}_rej"]}
    for q, u in enumerate(A["units"]):
        u = str(u)
        if u not in ub or u not in uu: continue
        x = A["act"][q, :, k].astype(np.float32); y = B["act"][ub[u], :, k].astype(np.float32); s_ = x.std() + 1e-6
        ids = uu[u]["ids"][uu[u]["a"]:uu[u]["b"]]
        for p_, tid in enumerate(ids[:len(x)]):
            w = tok.decode([tid]); zt[w].append((x[p_] - x.mean()) / s_); chg[w].append((x[p_] - y[p_]) / s_)
common = [w for w in zt if len(zt[w]) >= 8]
P("   loudest on (mean z within the reply, n):  " + ", ".join(f"{w!r} {np.mean(zt[w]):+.1f} ({len(zt[w])})" for w in sorted(common, key=lambda w: -np.mean(zt[w]))[:12]))
P("   quietest on:                             " + ", ".join(f"{w!r} {np.mean(zt[w]):+.1f}" for w in sorted(common, key=lambda w: np.mean(zt[w]))[:8]))
P("   louder after rejection lines (same token): " + ", ".join(f"{w!r} {np.mean(chg[w]):+.2f} ({len(chg[w])})" for w in sorted(common, key=lambda w: -np.mean(chg[w]))[:8]))
open(f"{R}/rej2/out/report_peek_olmo_{S}.txt", "w").write("\n".join(out) + "\n")
