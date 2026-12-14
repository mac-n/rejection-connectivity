"""gemma_sae_incontext_vm.py: IN-CONTEXT SAE reading of Gemma heads (job 4 of NEXT_MACHINE_PLAN.md; Niamh 15:17 "yes please"). Bluey, 3 Dec 2026. GPU VM. EXPLORATORY.
Same text as the connectome recordings (gemma_units.json; the 64 scored tokens of replies 2 and 3, after the rejection lines and after the neutral lines). For each scored token:
  r       = the real residual stream at the output of layer --sae-layer (Gemma Scope 2's hook point "model.layers.L.output")
  write_h = each target head's actual write on that token (its o_proj slice -> post_attention_layernorm, as in gemma_read_vm.py)
  a       = SAE features of r (JumpReLU: pre = r W_enc + b_enc; a = pre if pre > threshold else 0)
  a_wo_h  = SAE features of r - write_h (the head's DIRECT contribution removed; layers in between are not re-run: direct-path attribution, not an ablation)
  what head h makes fire, in context = a - a_wo_h.  Averaged over tokens, per conversation parity (odd/even), per condition.
Saves per condition: <out>/sae_ic__<cond>.npz with attr (2 parities, n_heads, n_features) float16 = mean over tokens of (a - a_wo_h), feat (2, n_features) = mean a, frac (2, n_features) =
share of tokens where the feature fires, heads (their names), npar. Written the moment each condition is done (resumable).
Reads the Hugging Face token from /content/hf_token if present (never printed) and deletes it once the model is loaded.
  python gemma_sae_incontext_vm.py --units /content/data/gemma_units.json --out /content/out/sae --target-layers 26-30 --sae-layer 31 \
         --sae-repo google/gemma-scope-2-27b-it --sae-folder resid_post/layer_31_width_65k_l0_medium"""
import argparse, json, os, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--units"); ap.add_argument("--out"); ap.add_argument("--repo", default="google/gemma-3-27b-it")
ap.add_argument("--target-layers", default="26-30"); ap.add_argument("--sae-layer", type=int, default=31); ap.add_argument("--sae-repo", default="google/gemma-scope-2-27b-it")
ap.add_argument("--sae-folder", default="resid_post/layer_31_width_65k_l0_medium"); ap.add_argument("--conds", default="t1_rej,t1_rejswap,t2_rej,t2_rejswap")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=32); A = ap.parse_args()
log = lambda s: print(time.strftime("%H:%M:%S ") + str(s), flush=True)
if os.path.exists("/content/hf_token"): os.environ["HF_TOKEN"] = open("/content/hf_token").read().strip(); log("hf token file found (not shown)")


def main():
    import torch
    from transformers import AutoModelForCausalLM
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
    lo, hi = map(int, A.target_layers.split("-")); TL = list(range(lo, hi + 1)); assert hi < A.sae_layer, "target heads must sit below the SAE layer"
    U = {k: (v[:A.limit] if A.limit else v) for k, v in json.load(open(A.units)).items() if k in A.conds.split(",")}; log(f"units: { {k: len(v) for k, v in U.items()} }")
    m = AutoModelForCausalLM.from_pretrained(A.repo, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    sae = load_file(hf_hub_download(A.sae_repo, f"{A.sae_folder}/params.safetensors")); cfg = json.load(open(hf_hub_download(A.sae_repo, f"{A.sae_folder}/config.json")))
    os.path.exists("/content/hf_token") and os.remove("/content/hf_token"); log("hf token file removed from the VM")
    assert cfg["hf_hook_point_in"] == f"model.layers.{A.sae_layer}.output", f"SAE hook point is {cfg['hf_hook_point_in']}, expected model.layers.{A.sae_layer}.output"
    We, be, th = (sae[k].to(dev).float() for k in ("w_enc", "b_enc", "threshold")); F = We.shape[1]; log(f"SAE {A.sae_folder}: {F} features, L0 target {cfg.get('l0')}")
    c = getattr(m.config, "text_config", m.config); NL, H, hd, D = c.num_hidden_layers, c.num_attention_heads, c.head_dim, c.hidden_size
    layers = [mod for _, mod in m.named_modules() if isinstance(mod, torch.nn.ModuleList) and len(mod) == NL and hasattr(mod[0], "self_attn")][0]; eps = layers[0].post_attention_layernorm.eps
    st = {}; span = [0, 0]
    def pre(l):
        def f(mod, args): st[("z", l)] = args[0][0, span[0]:span[1]].float()
        return f
    def oout(l):
        def f(mod, args, out): st[("x", l)] = out[0, span[0]:span[1]].float()
        return f
    def nout(l):
        def f(mod, args, out): st[("n", l)] = out[0, span[0]:span[1]].float()
        return f
    def resid(mod, args, out): st["r"] = (out[0] if isinstance(out, tuple) else out)[0, span[0]:span[1]].float()
    for l in TL:
        layers[l].self_attn.o_proj.register_forward_pre_hook(pre(l)); layers[l].self_attn.o_proj.register_forward_hook(oout(l)); layers[l].post_attention_layernorm.register_forward_hook(nout(l))
    layers[A.sae_layer].register_forward_hook(resid)
    WO = {l: layers[l].self_attn.o_proj.weight.detach().view(D, H, hd).float() for l in TL}; WP = {l: 1.0 + layers[l].post_attention_layernorm.weight.detach().float() for l in TL}
    names = [f"L{l}H{h}" for l in TL for h in range(H)]; NHt = len(names)
    enc = lambda x: x @ We + be; jr = lambda p: p * (p > th)
    for cond in U:
        fn = f"{A.out}/sae_ic__{cond}.npz"
        if os.path.exists(fn): log(f"skip {cond} (done)"); continue
        attr = torch.zeros(2, NHt, F, device=dev); feat = torch.zeros(2, F, device=dev); frac = torch.zeros(2, F, device=dev); npar = np.zeros(2); t0 = time.time(); checked = False
        for u in U[cond]:
            a, b = u["a"], u["b"]; span[0], span[1] = a, b; st.clear(); g = u["si"] % 2
            with torch.no_grad():
                m(input_ids=torch.tensor([u["ids"]], device=dev))
                W = torch.cat([torch.einsum("thk,dhk->thd", st[("z", l)].view(b - a, H, hd), WO[l]) * st[("x", l)].pow(2).mean(-1, keepdim=True).add(eps).rsqrt()[:, None, :] * WP[l] for l in TL], 1)   # tokens x heads x D
                if not checked:
                    err = max(float((W[:, k * H:(k + 1) * H].sum(1) - st[("n", l)]).norm() / st[("n", l)].norm()) for k, l in enumerate(TL)); checked = True
                    log(f"{cond} WRITE CHECK: target heads' writes add up to their layers' outputs within {err:.2%}")
                    if err > 0.05: raise RuntimeError("write check failed")
                P = enc(st["r"]); act = jr(P); feat[g] += act.mean(0); frac[g] += (act > 0).float().mean(0)
                for s0 in range(0, NHt, A.chunk):
                    Q = P[:, None, :] - W[:, s0:s0 + A.chunk] @ We                                                    # pre-activations with each head's write removed
                    attr[g, s0:s0 + A.chunk] += (act[:, None, :] - jr(Q)).mean(0)
            npar[g] += 1
        n_ = torch.tensor(np.maximum(npar, 1), device=dev, dtype=torch.float32)
        np.savez(fn + ".tmp.npz", attr=(attr / n_[:, None, None]).cpu().numpy().astype(np.float16), feat=(feat / n_[:, None]).cpu().numpy(), frac=(frac / n_[:, None]).cpu().numpy(),
                 heads=np.array(names), npar=npar); os.replace(fn + ".tmp.npz", fn)
        log(f"{cond}: {len(U[cond])} units, {(time.time() - t0) / max(1, len(U[cond])):.2f} s per unit; mean features firing per token {float((frac.sum(1) / n_).mean()):.1f}")
    log("SAE_IC_DONE")


if __name__ == "__main__":
    main()
