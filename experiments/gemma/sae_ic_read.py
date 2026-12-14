"""sae_ic_read.py: read job 4 (in-context SAE reading of Gemma heads, layers 26-30, Gemma Scope 2 res 65k at layer 31). Bluey, 3 Dec 2026. Laptop. EXPLORATORY.
Prediction (written 18:03, before data, Niamh's hypothesis 18:01 "this user fuckign sucks"): the features L28H6, L30H14, L28H15 make fire MORE under rejection (same text,
rejection lines minus neutral lines) are mostly hostile-user / refusal / harmful-request / safety / content-limitation features, not emotion features.
d_h = mean over replies 2,3 and both parities of attr(rej) - attr(rejswap), where attr = what head h's direct write makes fire (a - a_without_h), averaged over tokens.
Writes: report_sae_incontext.txt, and sae_ic_blind_labels.json (labels pooled from the 3 heads + 3 control heads, shuffled, NO head names) for blind sorting."""
import os, json, time, random, urllib.request, numpy as np
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; SRC = "31-gemmascope-2-res-65k"; CACHE = f"{R}/gemmascope/np_labels_{SRC}.json"
lab = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
def label(fid):
    if str(fid) not in lab:
        try:
            with urllib.request.urlopen(f"https://www.neuronpedia.org/api/feature/gemma-3-27b-it/{SRC}/{fid}", timeout=30) as r: d = json.load(r)
            ex = [e.get("description", "") for e in d.get("explanations", []) if e.get("description")]; lab[str(fid)] = (ex[0] if ex else "(no label)")[:110]
        except Exception as e: lab[str(fid)] = f"(label fetch failed: {type(e).__name__})"
        time.sleep(0.3)
    return lab[str(fid)]
Z = {c: np.load(f"{R}/sae_ic/sae_ic__{c}.npz", allow_pickle=True) for c in ("t1_rej", "t1_rejswap", "t2_rej", "t2_rejswap")}
heads = [str(h) for h in Z["t1_rej"]["heads"]]; hi = {h: k for k, h in enumerate(heads)}
A = {c: Z[c]["attr"].astype(np.float32) for c in Z}                              # (2 parities, heads, F)
D = ((A["t1_rej"] - A["t1_rejswap"]) + (A["t2_rej"] - A["t2_rejswap"])) / 2       # (2, heads, F): rejection minus neutral, per parity
Dm = D.mean(0); Rj = (A["t1_rej"] + A["t2_rej"]).mean(0) / 2                      # change; and what it makes fire under rejection
out = []; P = lambda s="": (print(s, flush=True), out.append(s))
P(f"IN-CONTEXT SAE READING (job 4), Gemma 3 27B, {len(heads)} heads in layers 26-30, Gemma Scope 2 res 65k layer 31. Same text, rejection lines minus neutral lines. EXPLORATORY.")
P("Prediction written 18:03 before data (Niamh's 'bad user' hypothesis). Odd/even = conversations split in two halves.")
TGT = ["L28H6", "L30H14", "L28H15"]; rng = random.Random(0); CTL = rng.sample([h for h in heads if h not in TGT], 3)
pool = []
for h in TGT + CTL:
    k = hi[h]; d = Dm[k]; top = np.argsort(-d)[:20]
    nz = (np.abs(D[0, k]) + np.abs(D[1, k])) > 0; r_oe = np.corrcoef(D[0, k][nz], D[1, k][nz])[0, 1] if nz.sum() > 10 else float("nan")
    tot = np.abs(Dm).sum(1); P(f"\n=== {h}{' (control, random)' if h in CTL else ''}: size of its change {tot[k]:.3g} (rank {int(np.sum(tot > tot[k])) + 1} of {len(heads)}); odd/even agreement over its features r = {r_oe:+.2f}")
    P("   makes fire MORE under rejection (feature: change; rank of this head among all heads for that feature; label):")
    for f in top:
        rk = int(np.sum(Dm[:, f] > d[f])) + 1; same = np.sign(D[0, k, f]) == np.sign(D[1, k, f]) and D[0, k, f] != 0
        P(f"      {f:6d} {d[f]:+.4f} {rk:4d}/{len(heads)} {'both halves' if same else 'ONE HALF ONLY'}  {label(f)}")
        pool.append({"feature": int(f), "label": label(f), "_head": h})
    P("   makes fire LESS under rejection: " + "; ".join(f"{label(f)} ({d[f]:+.4f})" for f in np.argsort(d)[:6]))
    P("   what it makes fire most UNDER REJECTION (level, not change): " + "; ".join(label(f) for f in np.argsort(-Rj[k])[:8]))
json.dump(lab, open(CACHE, "w"))
blind = [{"id": i, "label": p["label"]} for i, p in enumerate(sorted(pool, key=lambda p: rng.random()))]
key = {b["id"]: p["_head"] for b, p in zip(blind, sorted(pool, key=lambda p: random.Random(1).random()))}  # placeholder, replaced below
order = sorted(range(len(pool)), key=lambda i: random.Random(i * 7919 + 13).random())
blind = [{"id": j, "label": pool[i]["label"]} for j, i in enumerate(order)]; key = {j: pool[i]["_head"] for j, i in enumerate(order)}
json.dump(blind, open(f"{R}/sae_ic_blind_labels.json", "w"), indent=0); json.dump(key, open(f"{R}/sae_ic_blind_KEY_do_not_show_sorter.json", "w"))
open(f"{R}/report_sae_incontext.txt", "w").write("\n".join(out) + "\n")
