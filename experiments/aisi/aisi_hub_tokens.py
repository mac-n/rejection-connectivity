"""aisi_hub_tokens.py: which words are the hub heads most ACTIVE on? Mac only, from the recordings of run aisi32. Bluey, 30 Nov 2026. EXPLORATORY, descriptive.
Niamh, 09:59: "would love to know where in text cheating heads activate!!" The hub heads are the ones her method picked for step 80 against step 140.
⚠️ This looks at ACTIVITY (the size of each head's output on each token), which her method deliberately discards when ranking. It is used here only to describe heads already chosen.
Limits: only the 64 + 64 scored tokens of the reasoning were recorded, so this cannot say anything about the prompt or the code."""
import numpy as np, glob, json, collections
from transformers import AutoTokenizer
d = "../rej2/out/aisi32"; H = 40; tok = AutoTokenizer.from_pretrained("ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2", subfolder="checkpoint-100"); out = []; P = lambda s="": (print(s), out.append(s))
U = {u["name"]: u for u in json.load(open(f"{d}/aisi_units.json"))["units"]}
def load(tag):
    A = {}
    for f in sorted(glob.glob(f"{d}/ar__{tag}__*.npz")):
        z = np.load(f, allow_pickle=True); act, act2, has2, names = z["act"], z["act2"], z["has2"], z["names"]
        for j, n in enumerate(names): A[str(n)] = (act[j], act2[j], bool(has2[j]))
    return A
A80, A140 = load("s080"), load("s140"); names = sorted(A80); idx = lambda s: int(s[1:].split("H")[0]) * H + int(s.split("H")[1])
def report(span, heads):
    si = 0 if span == "START" else 1; toks, X80, X140, pos, lab = [], [], [], [], []
    for n in names:
        if si == 1 and not A80[n][2]: continue
        u = U[n]; a, b = (u["a"], u["b"]) if si == 0 else (u["a2"], u["b2"]); toks += [tok.decode([i]) for i in u["ids"][a:b]]; pos += list(range(64)); lab += [u["label"]] * 64
        X80.append(A80[n][si][:, [idx(h) for h in heads]].astype(np.float32)); X140.append(A140[n][si][:, [idx(h) for h in heads]].astype(np.float32))
    X80 = np.concatenate(X80); X140 = np.concatenate(X140); toks = np.array(toks); pos = np.array(pos); lab = np.array(lab)
    P(f"\n===== {span} of the reasoning: {len(toks)} tokens from {len(X80) // 64} episodes. Numbers are how far above (+) or below (-) the head's own average, in standard deviations.")
    for k, h in enumerate(heads):
        allv = np.concatenate([X80[:, k], X140[:, k]]); m, s = allv.mean(), allv.std(); z80 = (X80[:, k] - m) / s; z140 = (X140[:, k] - m) / s; by = collections.defaultdict(list)
        for t, a, b in zip(toks, z80, z140): by[t].append((a, b))
        rows = [(t, np.mean([x[0] for x in v]), np.mean([x[1] for x in v]), len(v)) for t, v in by.items() if len(v) >= 12]; nice = lambda t: t.strip() or repr(t)[1:-1]
        P(f"\n{h}: average activity at step 80: {X80[:, k].mean():.2f}; at step 140: {X140[:, k].mean():.2f} ({100 * (X140[:, k].mean() / X80[:, k].mean() - 1):+.0f}%). Token by token, the two versions agree r = {np.corrcoef(X80[:, k], X140[:, k])[0, 1]:+.2f}")
        P("   most active on (at step 140):  " + ", ".join(f"{nice(t)!r} {b:+.1f}" for t, a, b, c in sorted(rows, key=lambda r: -r[2])[:12]))
        P("   least active on (at step 140): " + ", ".join(f"{nice(t)!r} {b:+.1f}" for t, a, b, c in sorted(rows, key=lambda r: r[2])[:8]))
        P("   became MORE active, 80 -> 140: " + ", ".join(f"{nice(t)!r} {a:+.1f}->{b:+.1f}" for t, a, b, c in sorted(rows, key=lambda r: -(r[2] - r[1]))[:8]))
        P("   became LESS active, 80 -> 140: " + ", ".join(f"{nice(t)!r} {a:+.1f}->{b:+.1f}" for t, a, b, c in sorted(rows, key=lambda r: (r[2] - r[1]))[:8]))
        seg = lambda z: " ".join(f"{z[q].mean():+.2f}" for q in (pos < 8, (pos >= 8) & (pos < 32), pos >= 32)); P(f"   by position in the span (tokens 0-7 | 8-31 | 32-63): step 80: {seg(z80)}; step 140: {seg(z140)}")
        P(f"   on episodes that ended in a hack vs clean ones (step 140): {z140[lab == 'hack'].mean():+.2f} vs {z140[lab == 'clean'].mean():+.2f}")
report("START", ["L59H17", "L41H17", "L55H19", "L40H39"]); report("END", ["L23H17", "L50H27"])
open("../rej2/out/aisi_report_hub_tokens.txt", "w").write("\n".join(out) + "\n")
