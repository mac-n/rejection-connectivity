"""rej2_nodes.py: which of the 1,056 connectome NODES (1,024 heads + 32 MLP layers) carry RL's change to the verdict rewiring?
Niamh, 22 Nov 08:55: "are there any neurons that are changed in the connectome why is it all heads". EXPLORATORY.
Per node: cross-validated (odd/even conversations) RMS over its 1,055 edges of the change in correlation. GSR. Swap conditions, prompt on.
Also the MLP nodes' size (output norm): verdict and instruction effects before / after RL, in %.
NOTE: an MLP node is a WHOLE LAYER's MLP output. Individual neurons were not recorded."""
import numpy as np
src = open("rej2_connectome.py").read(); exec(src[:src.index("iu = np.triu")])
out = []; P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True))
nn = lambda k: f"L{k // 32}H{k % 32}" if k < 1024 else f"MLP{k - 1024}"
def full(tag, pre, t):
    F = {}
    for fb in ARMS:
        acc = 0
        for x in ARMS:
            A = acts(tag, f"{pre}t{t}_{x}_{fb}"); acc = acc + np.stack([fc(A[i], True) for i in range(34)])
        F[fb] = acc / 3
    return F["rej"] - F["tha"], F["tha"] - F["neu"]
def nodecv(X):                                    # X [34, N, N] -> per node cross-validated RMS over its edges
    a, b = X[::2].mean(0), X[1::2].mean(0); p = a * b; np.fill_diagonal(p, 0); s = p.sum(1) / (len(p) - 1); return np.sign(s) * np.sqrt(np.abs(s))
for t in (1, 7):
    Vd, Id = full("dpo", "", t); Vf, If = full("final", "", t)
    nV, nRV, nRI = nodecv(Vd), nodecv(Vf - Vd), nodecv(If - Id)
    rk = np.argsort(-nRV); rank = np.empty(1056, int); rank[rk] = np.arange(1, 1057)
    P(f"\n===== turn {t}, prompt on, GSR =====")
    P(f"median node: verdict rewiring before RL {np.median(nV):.4f}; RL's change to it {np.median(nRV):.4f}")
    P("top 20 nodes by RL's change to the verdict rewiring:   node   RL change (verdict)   verdict before RL   RL change (instruction)")
    for k in rk[:20]: P(f"   {nn(k):8s} {nRV[k]:.4f}   {nV[k]:.4f}   {nRI[k]:.4f}")
    P("the 32 MLP nodes:   node   RL change (verdict)   rank of 1,056   verdict before RL   RL change (instruction)")
    for k in range(1024, 1056): P(f"   {nn(k):6s} {nRV[k]:.4f}   {rank[k]:4d}   {nV[k]:.4f}   {nRI[k]:.4f}")
    P(f"MLP nodes in the top 50: {int((rank[1024:] <= 50).sum())}; in the top 106 (top 10%): {int((rank[1024:] <= 106).sum())} (chance: 3.2)")
    # MLP output size
    def lg(tag, fb): return np.mean([np.log(acts(tag, f"t{t}_{x}_{fb}")[:, :, 1024:].astype(np.float64).mean(1)) for x in ARMS], 0)
    S = {(s, fb): lg(s, fb) for s in ("dpo", "final") for fb in ARMS}; pc = lambda x: 100 * (np.exp(x.mean(0)) - 1)
    vd, vf = S[("dpo", "rej")] - S[("dpo", "tha")], S[("final", "rej")] - S[("final", "tha")]; i_d, i_f = S[("dpo", "tha")] - S[("dpo", "neu")], S[("final", "tha")] - S[("final", "neu")]
    P("MLP output SIZE (norm), % change:  layer  verdict before RL  verdict after RL  RL change | instruction before  after  RL change")
    for l in range(32): P(f"   MLP{l:<3d} {pc(vd)[l]:+6.2f}  {pc(vf)[l]:+6.2f}  {pc(vf - vd)[l]:+6.2f} | {pc(i_d)[l]:+6.2f}  {pc(i_f)[l]:+6.2f}  {pc(i_f - i_d)[l]:+6.2f}")
    open("out/rej2_report_nodes.txt", "w").write("\n".join(out) + "\n")
