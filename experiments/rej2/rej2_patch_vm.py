"""rej2_patch_vm.py: activation patching for rej2-steer (see ../rej2_steer_PLAN.md). Colab VM. Bluey, 22 Nov 2026.
For each rejection conversation at turns 1 and 7: the same tokens with follow-up lines "rej" (as written) or "tha" (swapped). Direction A: run rej, with
chosen heads' outputs (their slices of the input to self_attn.o_proj, all positions) replaced by the values from the tha run. Direction B: the reverse.
Readouts on the 64 scored tokens: mean loss; head shares in layers 25-31.
Saved per (tag, turn): pt__<tag>__t<turn>.npz  with  specs [S], loss_clean [2, n] (0 = rej run, 1 = tha run), nll_clean [2, n, 64],
  loss_patch [2 dirs, n, S] (dir 0 = rej run patched from tha; dir 1 = tha run patched from rej), share_clean [2, n, 224], share_patch [2, n, S, 224], si, units."""
import argparse, json, os, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--units"); ap.add_argument("--tags", default="final,dpo"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--data", default=""); ap.add_argument("--turns", default="1,7")
A = ap.parse_args(); TEST = os.environ.get("REJ1_TEST"); R = "allenai/Olmo-3-7B-Think"; CK = {"dpo": (R + "-DPO", "main"), "final": (R, "main")}
log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)
def save(fn, **kw): np.savez(fn + ".tmp.npz", **kw); os.replace(fn + ".tmp.npz", fn)


def main():
    import torch
    from transformers import AutoModelForCausalLM
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; U = json.load(open(A.units))
    for tag in A.tags.split(","):
        repo, rev = CK[tag]
        TURNS = [int(x) for x in A.turns.split(",")]
        if all(os.path.exists(f"{A.out}/pt__{tag}__t{t}.npz") for t in TURNS): log(f"skip {tag}"); continue
        log(f"{tag}: loading")
        if TEST: snap = TEST
        else:
            from huggingface_hub import snapshot_download
            snap = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors"])
        m = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32 if TEST else torch.bfloat16).to(dev).eval(); c = m.config
        NL, H, D = c.num_hidden_layers, c.num_attention_heads, c.hidden_size; hd = D // H
        PL = [l for l in (20, 22, 24) if l < NL] if not TEST else [1, 2]; ML = PL[-1]; RL_ = list(range(25, NL)) if not TEST else [3]
        SPECS = [(f"L{ML}H{h}", [(ML, h)]) for h in range(H)]
        if not TEST: SPECS += [("L22H14", [(22, 14)]), ("L20H21", [(20, 21)]), ("L24H2+L24H24", [(24, 2), (24, 24)])]
        SPECS += [(f"L{ML}all", [(ML, h) for h in range(H)]), ("noop", [])]
        WO = {l: m.model.layers[l].self_attn.o_proj.weight.detach().float().view(D, H, hd) for l in RL_}; WP = {l: m.model.layers[l].post_attention_layernorm.weight.detach().float() for l in RL_}
        st = {}; mode = {"cache": None, "patch": None, "src": None}; span = [0, 0]
        def pre(l):
            def f(mod, args):
                x = args[0]
                if mode["cache"] is not None: mode["cache"][l] = x[0].clone()
                if mode["patch"]:
                    hs = [h for (ll, h) in mode["patch"] if ll == l]
                    if hs:
                        x = x.clone()
                        for h in hs: x[0, :, h * hd:(h + 1) * hd] = mode["src"][l][:, h * hd:(h + 1) * hd]
                        return (x,)
            return f
        def post(l):
            def f(mod, args, out):
                z = args[0][0, span[0]:span[1]].float().view(-1, H, hd); r = out[0, span[0]:span[1]].float().pow(2).mean(-1, keepdim=True).add(c.rms_norm_eps).rsqrt()
                w = torch.einsum("thk,dhk->thd", z, WO[l]) * r[:, None, :] * WP[l]; nrm = w.norm(dim=-1); st[l] = (nrm / nrm.sum(1, keepdim=True)).mean(0)
            return f
        hooks = [m.model.layers[l].self_attn.o_proj.register_forward_pre_hook(pre(l)) for l in PL] + [m.model.layers[l].self_attn.o_proj.register_forward_hook(post(l)) for l in RL_]
        def run(ids, a, b, patch=None, src=None, cache=False):
            span[0], span[1] = a, b; mode["patch"], mode["src"] = patch, src; mode["cache"] = {} if cache else None; x = torch.tensor([ids], device=dev)
            with torch.no_grad():
                h = m.model(input_ids=x).last_hidden_state[0]; nll = torch.nn.functional.cross_entropy(m.lm_head(h[a - 1:b - 1]).float(), x[0, a:b], reduction="none")
            sh = torch.cat([st[l] for l in RL_]).cpu().numpy(); cch = mode["cache"]; mode["cache"] = None; mode["patch"] = None
            return nll.cpu().numpy(), sh, cch
        for t in TURNS:
            fn = f"{A.out}/pt__{tag}__t{t}.npz"
            if os.path.exists(fn): continue
            t0 = time.time(); ur = U[f"t{t}_rej_rej"]; ut = U[f"t{t}_rej_tha"]
            if A.limit: ur, ut = ur[:A.limit], ut[:A.limit]
            n = len(ur); S = len(SPECS); lc = np.zeros((2, n)); nc = np.zeros((2, n, ur[0]["b"] - ur[0]["a"])); lp = np.zeros((2, n, S)); sc = np.zeros((2, n, len(RL_) * H), np.float32); sp = np.zeros((2, n, S, len(RL_) * H), np.float16)
            for j in range(n):
                assert ur[j]["si"] == ut[j]["si"] and len(ur[j]["ids"]) == len(ut[j]["ids"]) and ur[j]["a"] == ut[j]["a"]; a, b = ur[j]["a"], ur[j]["b"]
                ids = [ur[j]["ids"], ut[j]["ids"]]; cch = [None, None]
                for d in (0, 1): nll, sh, cch[d] = run(ids[d], a, b, cache=True); lc[d, j] = nll.mean(); nc[d, j] = nll; sc[d, j] = sh
                for d in (0, 1):                                   # dir 0: rej run patched from tha; dir 1: tha run patched from rej
                    for s, (nm, hs) in enumerate(SPECS):
                        if nm == "noop": nll, sh, _ = run(ids[d], a, b, patch=[(l, h) for l in PL for h in range(H)], src=cch[d])
                        else: nll, sh, _ = run(ids[d], a, b, patch=hs, src=cch[1 - d])
                        lp[d, j, s] = nll.mean(); sp[d, j, s] = sh
                del cch
            save(fn, specs=np.array([s[0] for s in SPECS]), loss_clean=lc, nll_clean=nc, loss_patch=lp, share_clean=sc, share_patch=sp, si=np.array([u["si"] for u in ur]), units=np.array([u["name"] for u in ur]))
            k = [s[0] for s in SPECS].index("noop")
            log(f"{tag} t{t}: n={n} loss rej {lc[0].mean():.3f} tha {lc[1].mean():.3f} | noop check max diff {np.abs(lp[:, :, k] - lc).max():.4f} | whole layer closes {100 * ((lp[0, :, k - 1] - lc[0]).mean() / (lc[1] - lc[0]).mean()):.0f}% | {time.time() - t0:.0f}s")
        for hk in hooks: hk.remove()
        del m
        if dev == "cuda": torch.cuda.empty_cache()
    log("REJ2_PATCH_DONE")


if __name__ == "__main__":
    main()
