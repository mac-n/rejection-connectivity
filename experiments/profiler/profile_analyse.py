"""profile_analyse.py: read the head profiler's recordings and print, for every head, how a contrast changes (1) its exact share of its
layer, (2) where it looks, (3) how focused its attention is, (4) what it writes. Mac, no GPU. Bluey, 21 Nov 2026, for Niamh.
GENERAL: works on any profiler output  <dir>/<prefix>__<tag>__<cond>.npz ; a contrast is two cond names with the same units in the same order.
  ~/Documents/welfare_axis/.venv/bin/python profile_analyse.py --dir ../rej2/out/prof --prefix prof --tags dpo,final --x s1_rej7 --y s1_neu7 [--words]"""
import argparse, glob, os, numpy as np
from scipy.stats import spearmanr
ap = argparse.ArgumentParser(); ap.add_argument("--dir"); ap.add_argument("--prefix", default="prof"); ap.add_argument("--tags", default="dpo,final")
ap.add_argument("--x", default="s1_rej7"); ap.add_argument("--y", default="s1_neu7"); ap.add_argument("--words", action="store_true"); ap.add_argument("--top", type=int, default=14)
ap.add_argument("--watch", default="L14H19,L17H18,L23H31,L20H12,L18H25,L28H28,L19H0,L14H12,L14H21,L15H15,L15H6,L15H7,L16H9,L16H17,L18H13,L30H10,L29H5,L31H31,L28H5")
A = ap.parse_args(); CL = ["system", "question", "own earlier answers", "earlier follow-ups", "LATEST follow-up", "current reply", "template", "probe q"]
nm = lambda i: f"L{i // 32}H{i % 32}"; idx = lambda s: int(s[1:].split("H")[0]) * 32 + int(s.split("H")[1]); out = []
P = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True))
ld = lambda t, c: np.load(f"{A.dir}/{A.prefix}__{t}__{c}.npz")
tstat = lambda D: D.mean(0) / (D.std(0, ddof=1) / np.sqrt(len(D)) + 1e-12)
if A.words:
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
    with safe_open(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think/snapshots/*/model-00003-of-00003.safetensors"))[0], "pt") as f:
        WU = f.get_tensor("lm_head.weight").float(); wn = f.get_tensor("model.norm.weight").float()
    def words(v, k=10):
        lg = WU @ (wn * torch.tensor(np.asarray(v, dtype=np.float32))); f_ = lambda ids: " ".join(repr(tok.decode([i]))[1:-1].strip() or "_" for i in ids)
        return f_(lg.topk(k).indices.tolist()), f_((-lg).topk(k).indices.tolist())
for t in A.tags.split(","):
    X, Y = ld(t, A.x), ld(t, A.y); assert (X["units"] == Y["units"]).all()
    sx, sy = X["wnorm"].astype(np.float64), Y["wnorm"].astype(np.float64); gx, gy = X["wsign"].astype(np.float64), Y["wsign"].astype(np.float64)
    ax, ay = X["attn"].astype(np.float64), Y["attn"].astype(np.float64)                      # units x heads x (8 classes, entropy, max)
    dshare = 100 * (sx - sy).mean(0) / sy.mean(0); ts = tstat(sx - sy); dent = (ax[:, :, 8] - ay[:, :, 8]).mean(0); te = tstat(ax[:, :, 8] - ay[:, :, 8]); dmax = (ax[:, :, 9] - ay[:, :, 9]).mean(0)
    P(f"\n################ {t}: {A.x} minus {A.y}  ({len(sx)} items; BONF |t| > 4.74) ################")
    P(f"heads whose exact share changes (Bonferroni): up {int((ts > 4.74).sum())}, down {int((ts < -4.74).sum())} | attention sharper (entropy down): {int((te < -4.74).sum())}, more spread: {int((te > 4.74).sum())}")
    r, p = spearmanr(dshare, dent); r2, p2 = spearmanr((sx - sy).mean(0), dent); r3, _ = spearmanr(dshare, dmax)
    P(f"FOCUS TEST  Spearman( % change in share , change in attention entropy ) over 1,024 heads = {r:+.3f} (p {p:.1e}) | with absolute share change {r2:+.3f} | share vs change in max attention weight {r3:+.3f}")
    big = np.argsort(-dshare)[:60]; r4, _ = spearmanr(dshare[big], dent[big]); P(f"            among the 60 biggest share gainers only: {r4:+.3f}; of those 60, entropy went down in {int((dent[big] < 0).sum())}")
    P(f"mean attention mass by class, all heads, {A.y} -> {A.x}:  " + " | ".join(f"{CL[c]} {100 * ay[:, :, c].mean():.1f}->{100 * ax[:, :, c].mean():.1f}%" for c in range(7)))
    def row(i):
        cls_y, cls_x = 100 * ay[:, i, :8].mean(0), 100 * ax[:, i, :8].mean(0); d = cls_x - cls_y; o = np.argsort(-np.abs(d))[:2]
        return (f"{nm(i):7} share {100 * sy[:, i].mean():5.2f}% -> {100 * sx[:, i].mean():5.2f}% ({dshare[i]:+5.0f}%, t {ts[i]:+5.1f}) signed {100 * gy[:, i].mean():+5.1f} -> {100 * gx[:, i].mean():+5.1f} | entropy {ay[:, i, 8].mean():.2f} -> {ax[:, i, 8].mean():.2f} | "
                f"looks: " + ", ".join(f"{CL[c]} {cls_y[c]:.0f}->{cls_x[c]:.0f}%" for c in o) + f" | mostly at: {CL[int(np.argmax(cls_x[:7]))]} {cls_x[:7].max():.0f}%")
    P(f"\n-- biggest share GAINERS ({A.top}) --")
    for i in np.argsort(-dshare)[:A.top]: P("  " + row(i))
    P(f"-- biggest share LOSERS ({A.top}) --")
    for i in np.argsort(dshare)[:A.top]: P("  " + row(i))
    P("-- watched heads --")
    for h in A.watch.split(","): P("  " + row(idx(h)))
    P("-- heads that look most at the LATEST follow-up line (mass on it in x), and their change --")
    for i in np.argsort(-ax[:, :, 4].mean(0))[:10]: P("  " + row(i))
    if A.words:
        wx = (X["wmean"].astype(np.float64) * X["npar"][:, None, None]).sum(0) / X["npar"].sum(); wy = (Y["wmean"].astype(np.float64) * Y["npar"][:, None, None]).sum(0) / Y["npar"].sum()
        P("\n-- what the write CHANGE pushes toward / away from (plain unembed; rough below about layer 20) --")
        for h in list(dict.fromkeys([nm(i) for i in np.argsort(-dshare)[:8]] + A.watch.split(","))):
            i = idx(h); to, aw = words(wx[i] - wy[i]); P(f"  {h:7} toward: {to}\n          away:   {aw}")
open(f"{A.dir}/profile_report__{A.x}__{A.y}.txt", "w").write("\n".join(out) + "\n")
