"""rej2_neur_vm.py: record individual MLP NEURONS while every checkpoint reads the rej2 conversations. Colab VM. Bluey, 22 Nov 2026.
Niamh, 08:55-08:58: "are there any neurons that are changed in the connectome" / "can we get that running while we analyse".
RECORDING ONLY. Same units as last night's swap conditions (built on the Mac by rej2_neur_units.py and checked against last night's lengths).
A neuron = one of the 11,008 hidden units of a layer's MLP: the value that goes INTO the MLP's output matrix (down_proj), i.e. after the
activation and gate. All 32 layers. Per (checkpoint, cond), written the moment it is done (atomic, resumable):  nr__<tag>__<cond>.npz
  nmean  n x 32 x 11008   each neuron's mean value over the 64 scored tokens (float16)
  nabs   n x 32 x 11008   each neuron's mean ABSOLUTE value over the 64 scored tokens (float16)
  mnorm  n x 32           the MLP's output size (mean over tokens), to match the connectome's MLP nodes
  nll    n x 64           loss on the scored tokens (must match last night's rd__ files: the check that this is the same reading)
  seqlen, units, si
Attention here is the default implementation (last night: "eager"), so values can differ in the last decimal places.
Prompt-off conds (s0_) are recorded for dpo and final only unless --s0-all.   # NOT a stand-in: fewer checkpoints for one reading condition, stated.

  python rej2_neur_vm.py --out /content/out/rej2 --units /content/data/units_neur.json [--tags dpo,final] [--limit 2] [--purge]
"""
import argparse, json, os, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--units"); ap.add_argument("--tags", default=""); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--purge", action="store_true"); ap.add_argument("--s0-all", action="store_true"); ap.add_argument("--data", default="")
A = ap.parse_args()
TEST = os.environ.get("REJ1_TEST"); R = "allenai/Olmo-3-7B-Think"
CK = [("dpo", R + "-DPO", "main"), ("final", R, "main"), ("s0800", R, "step_0800"), ("s0400", R, "step_0400"), ("s1000", R, "step_1000"), ("s0200", R, "step_0200")]
log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)
def save(fn, **kw): np.savez(fn + ".tmp.npz", **kw); os.replace(fn + ".tmp.npz", fn)
# No deleting of checkpoints here: six checkpoints are about 90 GB and a fresh L4 VM has about 190 GB free.


def main():
    import torch
    from transformers import AutoModelForCausalLM
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
    U = json.load(open(A.units))
    if A.limit: U = {k: v[:A.limit] for k, v in U.items()}
    log(f"units: {len(U)} conds, {sum(map(len, U.values()))} units")
    tags = A.tags.split(",") if A.tags else [c[0] for c in CK]
    for tag, repo, rev in [c for c in CK if c[0] in tags]:
        conds = [c for c in sorted(U) if not c.startswith("s0_") or A.s0_all or tag in ("dpo", "final")]
        if all(os.path.exists(f"{A.out}/nr__{tag}__{c}.npz") for c in conds): log(f"skip {tag}"); continue
        t0 = time.time(); log(f"{tag}: loading {repo}@{rev}")
        if TEST: snap = TEST
        else:
            from huggingface_hub import snapshot_download
            snap = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors"])
        m = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32 if TEST else torch.bfloat16).to(dev).eval(); c = m.config
        NL, D = c.num_hidden_layers, c.hidden_size; st = {}; span = [0, 0]; hooks = []
        def pre(l):
            def f(mod, args): x = args[0][0, span[0]:span[1]].float(); st[("n", l)] = x.mean(0); st[("b", l)] = x.abs().mean(0)
            return f
        def post(l):
            def f(mod, args, out): st[("m", l)] = out[0, span[0]:span[1]].float().norm(dim=-1).mean()
            return f
        for l, layer in enumerate(m.model.layers):
            dp = layer.mlp.down_proj; assert dp.out_features == D and dp.in_features == c.intermediate_size, (dp.in_features, dp.out_features)
            hooks += [dp.register_forward_pre_hook(pre(l)), layer.mlp.register_forward_hook(post(l))]
        for cond in conds:
            fn = f"{A.out}/nr__{tag}__{cond}.npz"
            if os.path.exists(fn): continue
            t1 = time.time(); nm, nb, mn, nll, sl = [], [], [], [], []
            for u in U[cond]:
                a, b = u["a"], u["b"]; span[0], span[1] = a, b; x = torch.tensor([u["ids"]], device=dev)
                with torch.no_grad(): o = m(input_ids=x)
                nm.append(torch.stack([st[("n", l)] for l in range(NL)]).cpu().numpy().astype(np.float16)); nb.append(torch.stack([st[("b", l)] for l in range(NL)]).cpu().numpy().astype(np.float16))
                mn.append(torch.stack([st[("m", l)] for l in range(NL)]).cpu().numpy())
                nll.append(torch.nn.functional.cross_entropy(o.logits[0, a - 1:b - 1].float(), x[0, a:b], reduction="none").cpu().numpy()); sl.append(len(u["ids"])); del o
            save(fn, nmean=np.stack(nm), nabs=np.stack(nb), mnorm=np.stack(mn).astype(np.float32), nll=np.stack(nll), seqlen=np.array(sl),
                 units=np.array([u["name"] for u in U[cond]]), si=np.array([u["si"] for u in U[cond]]))
            log(f"{tag} {cond:14} n={len(sl)} loss {np.mean(nll):.3f} maxlen {max(sl)} {time.time() - t1:.0f}s")
            torch.cuda.empty_cache()
        for hk in hooks: hk.remove()
        del m; torch.cuda.empty_cache(); log(f"{tag}: done {time.time() - t0:.0f}s")
    log("REJ2_NEUR_DONE")


if __name__ == "__main__":
    main()
