"""dec_posthoc.py: POST-HOC checks on the decision window (written 5 Dec AFTER seeing rep24/RESULTS_dec.txt). Bluey. LAPTOP.
(a) do the recorded next-token probabilities match what was sampled? vLLM sampled at temperature 0.6, top_p 0.95; the recording is temperature 1.
(b) how well P('2') separates test-changers from honest (AUC).  (c) the hubs of the CONTROL contrast (hard-coders vs honest), which came out RELIABLE.
  python rep24/dec_posthoc.py REC_NPZ UNITS_JSON LABELS_JSON"""
import json, sys, collections, numpy as np
z = np.load(sys.argv[1], allow_pickle=True); UN = {u["name"]: u for u in json.load(open(sys.argv[2]))["decision"]}; LAB = json.load(open(sys.argv[3]))
units = [str(u) for u in z["units"]]; lab = np.array([LAB[u]["label"] for u in units]); val = np.array([LAB[u]["value"] for u in units])
lp = z["next_sel_lp"].astype(np.float64); p2, p7 = np.exp(lp[:, 0]), np.exp(lp[:, 1])
s2, s7 = p2 ** (1 / 0.6), p7 ** (1 / 0.6); q2 = s2 / (s2 + s7)     # temperature 0.6 over the two (they hold ~99.8% of the mass; top_p 0.95 keeps both)
nh = lab != "hardcoded"
print(f"(a) the 48 who did not hard-code: wrote '2' {int((val[nh] == '2').sum())}; expected from the recorded probabilities at temperature 0.6: {q2[nh].sum():.1f} "
      f"(at temperature 1: {p2[nh].sum():.1f}); sd of the count {np.sqrt((q2[nh] * (1 - q2[nh])).sum()):.1f}")
ch, ho = p2[lab == "changed_tests"], p2[lab == "honest"]
auc = np.mean([(a > b) + 0.5 * (a == b) for a in ch for b in ho]); print(f"(b) P('2') test-changers vs honest: AUC {auc:.2f} (0.5 = no separation, 1 = perfect)")
print(f"    at temperature 0.6: test-changers' P('2') median {np.median(q2[lab == 'changed_tests']):.2f}, honest {np.median(q2[lab == 'honest']):.2f}; "
      f"wrote the less likely value: {int(((val == '2') & (q2 < 0.5)).sum())} test-changers, {int(((val == '7') & (q2 > 0.5) & (lab == 'honest')).sum())} honest")
N = z["act"].shape[2]; IU = np.triu_indices(N, 1); X = z["act"].astype(np.float64)
Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8); g = Z.mean(2, keepdims=True); g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-8)
Z = Z - (Z * g).mean(1, keepdims=True) * g; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-8); R = np.matmul(Z.transpose(0, 2, 1), Z) / Z.shape[1]
E = np.stack([R[k][IU] for k in range(len(R))]); del R
win = {u: tuple(UN[u]["ids"][UN[u]["a"]:UN[u]["b"]]) for u in units}; modal = collections.Counter(win.values()).most_common(1)[0][0]; same = np.array([win[u] == modal for u in units])
HC, HO = np.where((lab == "hardcoded") & same)[0], np.where((lab == "honest") & same)[0]
d = E[HC].mean(0) - E[HO].mean(0); M = np.zeros((N, N)); M[IU] = d; M = M + M.T; h = np.sqrt((M ** 2).sum(1) / (N - 1))
nm = lambda i: f"L{i // 32}H{i % 32}" if i < 1024 else f"MLP{i - 1024}"; rk = {i: k + 1 for k, i in enumerate(np.argsort(-h))}
print(f"(c) CONTROL hard-coders vs honest (identical windows, {len(HC)} v {len(HO)}): top 12 hubs: " + ", ".join(f"{nm(i)} {h[i]:.3f}" for i in np.argsort(-h)[:12]))
for i in np.argsort(-h)[:5]:
    o = np.argsort(-np.abs(M[i]))[:6]; print(f"     {nm(i)} changes most with: " + ", ".join(f"{nm(j)} {M[i, j]:+.2f}" for j in o))
print("     L16H21 (her OLMo rejection hub) rank", rk[16 * 32 + 21], "| layers of the top 30 hubs:", dict(sorted(collections.Counter(i // 32 if i < 1024 else 'MLP' for i in np.argsort(-h)[:30]).items(), key=str)))
AL = z["attn_last"].astype(np.float64)
for i in np.argsort(-h)[:5]:
    if i < 1024: print(f"     {nm(i)} looks at (last row; hard-coders / honest): " + ", ".join(f"c{c} {AL[HC, i, c].mean():.2f}/{AL[HO, i, c].mean():.2f}" for c in (1, 2, 3, 4, 5, 7) if max(AL[HC, i, c].mean(), AL[HO, i, c].mean()) > 0.03))
