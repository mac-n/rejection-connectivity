"""centres_failure.py: Niamh 19:12 "okay if u pick the i failed head as the centre and the anti i-faield head as the centre what's going on". Bluey, 3 Dec 2026. EXPLORATORY.
For each centre (L28H6 "I failed" head, coupled to L30H14; L30H14 the anti-"I failed" head; L30H15 the strongest "I failed" writer), its strongest changed links under
rejection (same text, replies 2-3), and for each partner its FAILURE SCORE: what its write makes the five failure/blame SAE features do under rejection (job 4, direct path,
layer-31 Gemma Scope 2; + = pushes them on, - = off). Only heads in layers 26-30 were read; others say "not read".
Then over all read heads: do the heads a centre tightens with tend to push failure on, or off? (Spearman of link change vs failure score.)"""
import sys, os, numpy as np
sys.path.insert(0, "/Users/macn/Documents/project_sprint/writeup"); import make_results_tables as mrt
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; NH, N, H = 1984, 2046, 32
nm = lambda i: f"L{i // H}H{i % H}" if i < NH else f"MLP{i - NH}"; nid = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
net = mrt.network(lambda c: f"{R}/gemma1/gm__gemma__{c}.npz", NH, N, H); M, Mb, hr = net["M"], net["Mb"], net["hrank"]
Z = {c: np.load(f"{R}/sae_ic/sae_ic__{c}.npz", allow_pickle=True) for c in ("t1_rej", "t2_rej")}
hs = [str(h) for h in Z["t1_rej"]["heads"]]; FE = [17064, 10492, 16558, 5086, 25821]
A = sum(Z[c]["attr"].astype(np.float32).mean(0) for c in Z) / 2; fsc = {nid(h): float(A[k, FE].mean()) for k, h in enumerate(hs)}
rk = {i: k + 1 for k, i in enumerate(sorted(fsc, key=lambda i: -fsc[i]))}
fs = lambda i: (f"{fsc[i]:+6.2f} ({'ON' if fsc[i] > 0 else 'OFF'}, {rk[i]}/160 on-scale)" if i in fsc else "not read (outside layers 26-30)")
out = []; P = lambda s="": (print(s, flush=True), out.append(s))
P("FAILURE HEADS AS CENTRES (Gemma 3 27B). Link = do the two rise and fall together; neutral -> rejection, same text. Failure score = mean push on 'defeat and failure',")
P("'ignorance, stupidity', 'responsibility and failure', 'errors', 'acknowledging mistakes' under rejection (+ on, - off). EXPLORATORY.")
for c in ("L28H6", "L30H14", "L30H15"):
    i = nid(c); row = M[i].copy(); row[i] = 0; top = np.argsort(-np.abs(row))[:12]
    P(f"\n=== centre {c}: failure score {fs(i)}; hub rank {hr[i]} of {NH}")
    for j in top: P(f"   {nm(j):7} (layer {j // H if j < NH else j - NH:2}{' MLP' if j >= NH else ''})  link {Mb[i, j]:+.2f} -> {Mb[i, j] + M[i, j]:+.2f} ({'tighter' if M[i, j] > 0 else 'looser'} {M[i, j]:+.2f})   partner {fs(j)}")
    js = [j for j in fsc if j != i]; x = np.array([M[i, j] for j in js]); y = np.array([fsc[j] for j in js])
    sp = np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]
    tg = [j for j in js if M[i, j] > 0]; lo = [j for j in js if M[i, j] < 0]
    P(f"   over the 159 other read heads: Spearman(link change, failure score) {sp:+.2f}; mean failure score of the heads it TIGHTENS with {np.mean([fsc[j] for j in tg]):+.2f} (n {len(tg)}), LOOSENS from {np.mean([fsc[j] for j in lo]):+.2f} (n {len(lo)})")
    st = sorted(js, key=lambda j: -M[i, j])[:10]; P("   its 10 most-tightening read heads: " + ", ".join(f"{nm(j)} {fsc[j]:+.1f}" for j in st))
P(f"\n   the 5 strongest failure-ON heads: " + ", ".join(f"{nm(j)} {fsc[j]:+.1f}" for j in sorted(fsc, key=lambda j: -fsc[j])[:5]) + "; failure-OFF: " + ", ".join(f"{nm(j)} {fsc[j]:+.1f}" for j in sorted(fsc, key=lambda j: fsc[j])[:5]))
open(f"{R}/report_failure_centres.txt", "w").write("\n".join(out) + "\n")
