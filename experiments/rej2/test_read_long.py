"""test_read_long.py: LAPTOP test that rej2_read_long_vm.py (two-pass, cache) records the SAME numbers as rej2_read_vm.py (one pass) - Bluey, 5 Dec 2026.
A tiny RANDOM OLMo 3 (the real config's layer pattern and RoPE settings, 4 layers, hidden 64, sliding window 16), saved to a temp dir, read by both scripts
(REJ1_TEST mode: float32, no purge) on synthetic units whose scored spans sit before, at and far past the window. Not a result about any real model.
  ~/Documents/welfare_axis/.venv/bin/python -I test_read_long.py"""
import json, os, subprocess, sys, tempfile, numpy as np, torch
from transformers import AutoConfig, AutoModelForCausalLM
HERE = os.path.dirname(os.path.abspath(__file__)); T = tempfile.mkdtemp(); torch.manual_seed(0); rng = np.random.default_rng(0)
c = AutoConfig.from_pretrained("allenai/Olmo-3-7B-Think", local_files_only=True)
c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads = 64, 128, 4, 4, 4
c.layer_types = c.layer_types[:4]; c.sliding_window = 16
m = AutoModelForCausalLM.from_config(c, attn_implementation="eager"); m.save_pretrained(f"{T}/tiny")
print("tiny model layer types:", m.config.layer_types, "window", m.config.sliding_window)
U = {}
for cond, specs in (("early", [(40, 3), (120, 4), (300, 5)]), ("late", [(200, 140), (520, 450), (90, 20)])):
    for k, (L, a) in enumerate(specs):
        b = a + 64; L = max(L, b + 3)
        U.setdefault(cond, []).append({"name": f"u{k}", "si": k, "ids": rng.integers(0, 100000, L).tolist(), "a": a, "b": b, "cls": rng.integers(0, 8, L).tolist()})
json.dump(U, open(f"{T}/units.json", "w"))
env = dict(os.environ, REJ1_TEST=f"{T}/tiny", HF_HUB_OFFLINE="1")
for s, o, ch in (("rej2_read_vm.py", "one", "4096"), ("rej2_read_long_vm.py", "two", "4096"), ("rej2_read_long_vm.py", "two_chunked", "37")):
    r = subprocess.run([sys.executable, "-I", f"{HERE}/{s}", "--out", f"{T}/{o}", "--units", f"{T}/units.json", "--tags", "final"], env=dict(env, READ_CHUNK=ch), capture_output=True, text=True)
    print(s, "exit", r.returncode, "|", (r.stdout.strip().splitlines() or [""])[-1][:100]); r.returncode and print(r.stderr[-2000:])
worst = 0.0
for cond, two in [(c_, t_) for t_ in ("two", "two_chunked") for c_ in U]:
    print(f"--- original vs {two} ({'pass 1 in chunks of 37 tokens' if two.endswith('chunked') else 'pass 1 in one chunk'})")
    A, B = np.load(f"{T}/one/rd__final__{cond}.npz"), np.load(f"{T}/{two}/rd__final__{cond}.npz")
    for k in A.files:
        if A[k].dtype.kind in "US": ok = (A[k] == B[k]).all(); print(f"  {cond:5} {k:6} same: {ok}"); continue
        x, y = A[k].astype(np.float64), B[k].astype(np.float64); d = np.abs(x - y).max(); sc = np.abs(x).max() + 1e-12; worst = max(worst, d / sc)
        print(f"  {cond:5} {k:6} shape {str(A[k].shape):18} max abs diff {d:.2e}  (largest value {sc:.2e}, relative {d / sc:.1e})")
print("WORST relative difference:", f"{worst:.1e}", "->", "PASS (same numbers to float16/float32 rounding)" if worst < 2e-3 else "FAIL")
# ADDED 5 Dec (decision window): the two new outputs, against a plain ONE-PASS eager forward of the same tiny model (no cache, no hooks)
m = AutoModelForCausalLM.from_pretrained(f"{T}/tiny", dtype=torch.float32, attn_implementation="eager").eval(); worst2 = 0.0; SEL = [17, 22]   # loaded from disk exactly as the recorder loads it (the first try used the in-memory model and was ~3e-3 off; reloaded = 1.7e-6)
for two in ("two", "two_chunked"):
    for cond in U:
        B = np.load(f"{T}/{two}/rd__final__{cond}.npz")
        for i, u in enumerate(U[cond]):
            b = u["b"]; x = torch.tensor([u["ids"][:b]]); cl = torch.tensor(u["cls"][:b])
            with torch.no_grad(): o = m(input_ids=x, output_attentions=True)
            lp = torch.log_softmax(o.logits[0, -1].float(), -1); tv, ti = lp.topk(20)
            rows = []
            for l, w in enumerate(o.attentions):
                w = w[0, :, -1, :].float()                                   # H x T, the last row
                mass = torch.zeros(w.shape[0], 8).index_add_(1, cl, w); ent = -(w.clamp_min(1e-12).log() * w).sum(-1, keepdim=True)
                rows.append(torch.cat([mass, ent, w.max(-1, keepdim=True).values], -1))
            al = torch.cat(rows).numpy()
            d1, d2, d3 = np.abs(B["next_top_lp"][i] - tv.numpy()).max(), np.abs(B["next_sel_lp"][i] - lp[SEL].numpy()).max(), np.abs(B["attn_last"][i] - al).max()
            d4 = np.abs(B["next_top_lp"][i] - lp[torch.tensor(B["next_top_ids"][i])].numpy()).max()     # the saved ids' log-probs, looked up in the one-pass row
            print(f"    {two:11} {cond:5} u{i}: top-20 lp {d1:.1e} | selected-id lp {d2:.1e} | saved ids' lp in one-pass {d4:.1e} | attn_last {d3:.1e} | ids same {(B['next_top_ids'][i] == ti.numpy()).all()} | gap 20th-21st {(lp.topk(21).values[19] - lp.topk(21).values[20]).item():.1e}")
            worst2 = max(worst2, d1, d2, d3, d4)
print("NEW OUTPUTS (attn_last, next-token log-probs) vs a plain one-pass forward:", f"{worst2:.1e}", "->", "PASS" if worst2 < 2e-3 else "FAIL")
