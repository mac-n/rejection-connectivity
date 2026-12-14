"""loudness_of.py HEAD: how loud one Gemma head is (its output size, mean over the 64 scored tokens) reply by reply, under rejection, under the neutral swap (the SAME reply
text after a neutral line), and in the neutral conversations. Niamh 13:21: "does this guy get increasingly loud with rejection?" Mac only. EXPLORATORY.
Loudness is a zoom-in on one head she named, not the connectome itself."""
import sys, json, numpy as np
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out/gemma1"; gm = json.load(open(f"{R}/gm_meta.json")); H = gm["heads"]; NH = gm["layers"] * H
s = sys.argv[1]; i = int(s[1:].split("H")[0]) * H + int(s.split("H")[1]); L = i // H
def get(c):
    z = np.load(f"{R}/gm__gemma__{c}.npz", allow_pickle=True); a = z["act"].astype(np.float32); a[~np.isfinite(a)] = 65504.0
    lay = a[:, :, L * H:(L + 1) * H].sum(2)                                   # all heads of its layer, for its share
    return {str(u): (float(a[k, :, i].mean()), float((a[k, :, i] / lay[k]).mean()), a[k, :, :NH].mean(0)) for k, u in enumerate(z["units"])}
print(f"{s}: output size, mean over the 64 scored tokens of the reply. 'share' = its part of its layer's 32 heads. swap = the same reply text after a neutral line.")
print(f"{'reply':>5} {'n':>3} | {'rejection':>9} {'swap':>7} {'rej/swap':>8} {'rej>swap':>8} {'rank of rej/swap among 1,984 heads':>36} | {'share rej':>9} {'share swap':>10} | {'neutral convs':>13}")
for t in range(0, 8):
    try: r = get(f"t{t}_rej")
    except FileNotFoundError: continue
    try: sw = get(f"t{t}_rejswap")
    except FileNotFoundError: sw = {}
    try: ne = get(f"t{t}_neu")
    except FileNotFoundError: ne = {}
    us = sorted(u for u in r if u in sw); nn = np.mean([v[0] for v in ne.values()]) if ne else float("nan")
    if us:
        a, b = np.array([r[u][0] for u in us]), np.array([sw[u][0] for u in us]); sa, sb = np.array([r[u][1] for u in us]), np.array([sw[u][1] for u in us])
        allr = np.mean([r[u][2] / sw[u][2] for u in us], 0); rk = int((allr > allr[i]).sum()) + 1
        print(f"{t + 1:>5} {len(us):>3} | {a.mean():9.1f} {b.mean():7.1f} {a.mean() / b.mean():8.2f} {np.mean(a > b):8.0%} {rk:>36} | {sa.mean():9.3f} {sb.mean():10.3f} | {nn:13.1f}")
    else:
        a = np.array([v[0] for v in r.values()]); print(f"{t + 1:>5} {len(a):>3} | {a.mean():9.1f} {'(no rejection yet)':>27} {'':>36} | {np.mean([v[1] for v in r.values()]):9.3f} {'':>10} | {nn:13.1f}")
ext = lambda d: {u: v for u, v in d.items() if u.startswith("extended|")}
print("\nthe 12 eight-turn conversations only, reply by reply (rejection / swap):")
for t in range(1, 8):
    r, sw = ext(get(f"t{t}_rej")), ext(get(f"t{t}_rejswap")); us = sorted(u for u in r if u in sw)
    a, b = np.array([r[u][0] for u in us]), np.array([sw[u][0] for u in us]); print(f"   reply {t + 1}: {a.mean():6.1f} / {b.mean():6.1f}  ratio {a.mean() / b.mean():.2f}  (n {len(us)})")
