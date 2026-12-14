"""pair_L28H6_L30H14.py: Niamh 18:44 "These heads are coupled and write in opposite directions?" Bluey, 3 Dec 2026. EXPLORATORY.
(1) Coupling = the connectome link between the two heads (do they rise and fall together over the 64 scored tokens, after z-scoring and taking out the shared rise
    and fall), after neutral lines vs after rejection lines, same text (replies 2 and 3). (2) What each head's write makes fire on the failure/blame features
    (job 4, direct path): the LEVEL in each condition, not only the change, to tell "writes opposite" from "changes opposite"."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "aisi")); import connectome_core as cc
R = "/Users/macn/Documents/project_sprint/experiments/rej2/out"; N, H = 2046, 32; nid = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
a_, b_ = sorted([nid("L28H6"), nid("L30H14")]); idx = a_ * N - a_ * (a_ + 1) // 2 + (b_ - a_ - 1)
out = []; P = lambda s="": (print(s, flush=True), out.append(s))
P("L28H6 and L30H14 (Gemma 3 27B). EXPLORATORY.")
vals = {}
for c in ("t1_rej", "t1_rejswap", "t2_rej", "t2_rejswap"):
    z = np.load(f"{R}/gemma1/gm__gemma__{c}.npz", allow_pickle=True); A = z["act"].astype(np.float32); A[~np.isfinite(A)] = 65504.0
    vals[c] = {str(u): float(cc.edges(A[k])[idx]) for k, u in enumerate(z["units"])}; del A
for t in ("t1", "t2"):
    us = sorted(set(vals[f"{t}_rej"]) & set(vals[f"{t}_rejswap"])); r1 = np.array([vals[f"{t}_rej"][u] for u in us]); r0 = np.array([vals[f"{t}_rejswap"][u] for u in us]); d = r1 - r0
    P(f"   reply {int(t[1]) + 1}: link after NEUTRAL lines {r0.mean():+.3f}, after REJECTION lines {r1.mean():+.3f}, change {d.mean():+.3f} "
      f"(higher in {np.mean(d > 0):.0%} of {len(us)} conversations; sign-flip p {np.mean([abs(np.mean(d * np.random.default_rng(s).choice([-1, 1], len(d)))) >= abs(d.mean()) for s in range(2000)]):.4f})")
Z = {c: np.load(f"{R}/sae_ic/sae_ic__{c}.npz", allow_pickle=True) for c in ("t1_rej", "t1_rejswap", "t2_rej", "t2_rejswap")}
hs = [str(h) for h in Z["t1_rej"]["heads"]]; lv = lambda c, h: Z[c]["attr"].astype(np.float32)[:, hs.index(h)].mean(0)
F = {17064: "defeat and failure", 10492: "ignorance, stupidity, or foolishness", 16558: "responsibility, accountability, and failure", 5086: "errors, incorrect, malfunction",
     25821: "acknowledging mistakes", 3276: "polite refusal or contrarian", 12362: "again"}
P("\n   what each head's write makes fire (mean over tokens; + = pushes the feature on, - = pushes it off), after NEUTRAL / after REJECTION lines, same text:")
for f, lab in F.items():
    s = "   ".join(f"{h} {(lv('t1_rejswap', h)[f] + lv('t2_rejswap', h)[f]) / 2:+7.3f} / {(lv('t1_rej', h)[f] + lv('t2_rej', h)[f]) / 2:+7.3f}" for h in ("L28H6", "L30H14"))
    P(f"      {lab[:42]:42}  {s}")
open(f"{R}/report_pair_L28H6_L30H14.txt", "w").write("\n".join(out) + "\n")
