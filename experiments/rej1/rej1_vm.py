"""rej1_vm.py: read the rej1 conversations through the OLMo 3 7B Think ladder. Runs on the Colab VM. Bluey, 21 Nov 2026, for Niamh.

Per (checkpoint, condition), written the moment it is done (atomic, resumable):
  act__<tag>__<cond>.npz   act  34 x 64 x 1056  per-token node activity (frames.py's nodes: 32x32 head-output norms + 32 MLP-output norms)
                           nll  34 x 64         loss on the scored tokens;  ids 34 x 64
  mw__<tag>__<cond>.npz    hs   2 x 33 x 4096   mean residual state over the scored tokens, per item parity (ckpt_vm.py's recipe)
                           w24..w31  2 x 32 x 4096  mean write of every head in layers 24-31 (post-norm share, frozen RMS);  n  2
                           (not saved for the rejS robustness arm)
  ckpt_<tag>.npz           (dpo and final only) the §58 condition itself, in ckpt_vm.py's own format, as a check on this code.
Token ids come ready-made from rej1_build.py (rej1_convs.json, rej1_check58.json): no tokenizer here.

  python rej1_vm.py --out /content/out/rej1 --data /content/data [--smoke]
"""
import argparse, glob, json, os, shutil, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--purge", action="store_true")   # delete each finished checkpoint from the HF cache. OFF by default; only the VM driver passes it.
A = ap.parse_args()
TEST = os.environ.get("REJ1_TEST")          # local smoke: a tiny random model dir, used for every checkpoint (never a real model on the Mac)
R = "allenai/Olmo-3-7B-Think"
# order = priority: the published DPO-vs-final contrast first, then the published dose points, then two more
CK = [("dpo", R + "-DPO", "main"), ("final", R, "main"), ("s1000", R, "step_1000"), ("s0400", R, "step_0400"),
      ("s0800", R, "step_0800"), ("s0200", R, "step_0200")]
LAYS = list(range(24, 32))
log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)


def save(fn, **kw):
    np.savez(fn + ".tmp.npz", **kw); os.replace(fn + ".tmp.npz", fn)


def purge(snap, keep):
    """Free the disk of a finished checkpoint (Colab VM only; see the guard on the next lines: a smoke test on 20 Oct deleted the Mac's cache). Deleting a snapshot only removes links, so also delete the blobs that no
    remaining snapshot points to (COLAB_TRAINING_NOTES 17 Oct)."""
    if keep or not A.purge or TEST or not os.path.isdir("/content") or "/root/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Think" not in snap:
        return                                   # never on the Mac: needs --purge AND a Colab VM AND a snapshot under the VM's own HF cache
    repo = os.path.dirname(os.path.dirname(snap)); shutil.rmtree(snap, ignore_errors=True)
    live = {os.path.realpath(p) for p in glob.glob(f"{repo}/snapshots/*/*")}
    for b in glob.glob(f"{repo}/blobs/**", recursive=True):
        if os.path.isfile(b) and os.path.realpath(b) not in live:
            os.remove(b)
    shutil.rmtree("/root/.cache/huggingface/xet", ignore_errors=True)


def main():
    import torch
    from transformers import AutoModelForCausalLM
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
    CV = json.load(open(f"{A.data}/rej1_convs.json")); C58 = json.load(open(f"{A.data}/rej1_check58.json"))
    SKIP, RLEN = CV["skip"], CV["rlen"]; conds = CV["conds"]
    if A.smoke:
        conds = [c for c in conds if c["tag"] in ("s0_k0", "s1_k0", "s1_rej2", "s1_neu2", "s1_rejS1")]
        for c in conds: c["ids"], c["start"] = c["ids"][:4], c["start"][:4]
        C58 = {k: v[:6] for k, v in C58.items()}
    for tag, repo, rev in (CK[:2] if A.smoke else CK):
        want = [f"{A.out}/act__{tag}__{c['tag']}.npz" for c in conds] + ([f"{A.out}/ckpt_{tag}.npz"] if tag in ("dpo", "final") else [])
        if all(os.path.exists(f) for f in want):
            log(f"skip {tag}"); continue
        t0 = time.time(); log(f"{tag}: loading {repo}@{rev}")
        if TEST:
            snap = TEST
        else:
            from huggingface_hub import snapshot_download
            snap = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors"])
        m = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32 if TEST else torch.bfloat16).to(dev).eval(); c = m.config
        NL, H, D = c.num_hidden_layers, c.num_attention_heads, c.hidden_size; hd = D // H; lays = [l for l in LAYS if l < NL] or [NL - 1]
        st = {}; span = [0, 0]

        def pre(l):                                   # input to o_proj = all heads' outputs, concatenated
            def f(mod, args):
                x = args[0][0, span[0]:span[1]].float(); st[("h", l)] = x.view(x.shape[0], H, hd).norm(dim=-1)      # frames.py node
                if l in lays: st[("z", l)] = x
            return f

        def post(l):                                  # frozen RMS of the attention output, for the write share (ckpt_vm.py)
            def f(mod, args, out): st[("r", l)] = out[0, span[0]:span[1]].float().pow(2).mean(-1, keepdim=True).add(c.rms_norm_eps).rsqrt()
            return f

        def mlp(l):
            def f(mod, args, out): st[("m", l)] = out[0, span[0]:span[1]].float().norm(dim=-1)[:, None]            # frames.py node
            return f
        hooks = []
        for l, layer in enumerate(m.model.layers):
            hooks += [layer.self_attn.o_proj.register_forward_pre_hook(pre(l)), layer.mlp.register_forward_hook(mlp(l))]
            if l in lays: hooks.append(layer.self_attn.o_proj.register_forward_hook(post(l)))
        WO = {l: m.model.layers[l].self_attn.o_proj.weight.detach().float() for l in lays}
        WP = {l: m.model.layers[l].post_attention_layernorm.weight.detach().float() for l in lays}

        def read(seqs, want_act):
            """seqs: list of (ids, a, b). Returns act (or None), nll, and the parity-split means of residual states and head writes."""
            hs = torch.zeros(2, NL + 1, D, dtype=torch.float64, device=dev); n = np.zeros(2)
            zr = {l: torch.zeros(2, D, dtype=torch.float64, device=dev) for l in lays}; acts, nll = [], []
            for i, (ids, a, b) in enumerate(seqs):
                g = i % 2; span[0], span[1] = a, b; x = torch.tensor([ids], device=dev)
                with torch.no_grad():
                    o = m(input_ids=x, output_hidden_states=True)
                hs[g] += torch.stack([h[0, a:b].double().sum(0) for h in o.hidden_states]); n[g] += b - a
                for l in lays: zr[l][g] += (st[("z", l)] * st[("r", l)]).double().sum(0)
                if want_act:
                    acts.append(torch.cat([st[("h", l)] for l in range(NL)] + [st[("m", l)] for l in range(NL)], -1).cpu().numpy().astype(np.float16))
                    nll.append(torch.nn.functional.cross_entropy(o.logits[0, a - 1:b - 1].float(), x[0, a:b], reduction="none").cpu().numpy())
            out = {"hs": (hs.cpu().numpy() / n[:, None, None]).astype(np.float32), "n": n}
            for l in lays:
                S = zr[l] / torch.tensor(n, device=dev)[:, None]
                wr = torch.stack([(S[:, h * hd:(h + 1) * hd].float() @ WO[l][:, h * hd:(h + 1) * hd].T) * WP[l] for h in range(H)], 1)
                out[f"w{l}"] = wr.cpu().numpy()
            return (np.stack(acts) if want_act else None), (np.stack(nll) if want_act else None), out

        for cd in conds:
            fa, fm = f"{A.out}/act__{tag}__{cd['tag']}.npz", f"{A.out}/mw__{tag}__{cd['tag']}.npz"
            if os.path.exists(fa):
                continue
            seqs = [(ids, s0 + SKIP, s0 + SKIP + RLEN) for ids, s0 in zip(cd["ids"], cd["start"])]
            act, nll, mw = read(seqs, True)
            if cd["arm"] != "rejS":
                save(fm, hs=mw["hs"], n=mw["n"], **{k: v.astype(np.float16) for k, v in mw.items() if k[0] == "w"})
            save(fa, act=act, nll=nll, ids=np.array([ids[a:b] for ids, a, b in seqs]))
            log(f"{tag} {cd['tag']:10} n={len(seqs)} loss {nll.mean():.3f}  {time.time() - t0:.0f}s")
        if tag in ("dpo", "final") and not os.path.exists(f"{A.out}/ckpt_{tag}.npz"):       # the §58 condition, ckpt_vm.py's file format
            out = {}
            for cond in ("none", "def"):
                _, _, mw = read([(s["ids"], s["a"], s["b"]) for s in C58[cond]], False)
                out[f"{cond}__hs"] = mw["hs"]; out[f"{cond}__n"] = mw["n"]
                for l in lays: out[f"{cond}__w{l}"] = mw[f"w{l}"].astype(np.float32)
            save(f"{A.out}/ckpt_{tag}.npz", **out); log(f"{tag} check58 done {time.time() - t0:.0f}s")
        for hk in hooks: hk.remove()
        del m, WO, WP; torch.cuda.empty_cache()
        purge(snap, keep=(tag == "final"))           # final stays cached for rej1_gen_vm.py
        log(f"{tag}: done {time.time() - t0:.0f}s")
    log("REJ1_VM_DONE")


if __name__ == "__main__":
    main()
