"""gemma_read_vm.py: Gemma READS its own "Gemma Needs Help" conversations and every head is recorded. Colab or RunPod VM. Bluey, 30 Nov 2026, for Niamh.
RECORDING ONLY: no analysis here, nothing is switched off or steered. The Gemma counterpart of rej2_read_vm.py (OLMo); the layer layout below was read from the model's own code on 30 Nov.

Step 1 of Niamh's connectome method, the same node definition as in OLMo: for each unit and each of the 64 scored tokens,
  the size of every attention head's output (the norm of its slice of the input to o_proj) and the size of every MLP layer's output (the mlp module's output).
Also, for her step 4:
  attn    where each head looks from the scored tokens: attention mass on the kinds of token (see gemma_units.py), entropy, max weight
  wmean   what each head WRITES: its mean write vector (per parity of the conversation index, for an odd/even check).
          In Gemma a head's write = o_proj (its slice) -> post_attention_layernorm, i.e. (W z) * rsqrt(mean(x^2) + eps) * (1 + weight), with x the layer's whole o_proj output.
          Checked on the first unit of every condition: the heads' writes must add up to the layer's actual post-norm output. If they do not, writes are switched off and it says so.
  words   at the end, on this machine: for the comparisons in --word-pairs, the tokens each head's write moves toward and away from. Plain unembed: final norm (1 + weight), then the output matrix.
          # STAND-IN: no J-lens exists for Gemma (the OLMo words used one). The OLMo heads are to be re-read the same plain way for comparison.
  lp      our log-probability of each scored token (the model's own text should score well: a check that the right tokens went in).
Per condition, written the moment it is done (atomic, resumable):  <out>/gm__<tag>__<cond>.npz ; plus gm_meta.json, gm_words.json.
NOTE: most of Gemma's layers attend only within a sliding window (config.sliding_window tokens back); which layers are saved in gm_meta.json.

  python gemma_read_vm.py --units /content/data/gemma_units.json --out /content/out/rej2 [--repo google/gemma-3-27b-it] [--tag gemma] [--limit N]"""
import argparse, json, os, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--units"); ap.add_argument("--out"); ap.add_argument("--repo", default="google/gemma-3-27b-it"); ap.add_argument("--tag", default="gemma"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--word-pairs", default="t1_rej-t1_rejswap,t2_rej-t2_rejswap,t1_rej-t1_neu,t2_rej-t2_neu"); ap.add_argument("--budget-min", type=float, default=0); A = ap.parse_args(); NC = 8
log = lambda s: print(time.strftime("%H:%M:%S ") + str(s), flush=True)
def save(fn, **kw): np.savez(fn + ".tmp.npz", **kw); os.replace(fn + ".tmp.npz", fn)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; tok = AutoTokenizer.from_pretrained(A.repo)
    U = {k: v[:A.limit] if A.limit else v for k, v in json.load(open(A.units)).items()}; log(f"units: { {k: len(v) for k, v in sorted(U.items())} }")
    m = AutoModelForCausalLM.from_pretrained(A.repo, dtype=torch.bfloat16 if dev == "cuda" else torch.float32, attn_implementation="eager").to(dev).eval()
    c = getattr(m.config, "text_config", m.config); NL, H, hd, D = c.num_hidden_layers, c.num_attention_heads, c.head_dim, c.hidden_size
    cand = [mod for _, mod in m.named_modules() if isinstance(mod, torch.nn.ModuleList) and len(mod) == NL and hasattr(mod[0], "self_attn") and hasattr(mod[0], "post_attention_layernorm")]
    assert len(cand) == 1, f"expected one list of {NL} decoder layers, found {len(cand)}"; layers = cand[0]; eps = layers[0].post_attention_layernorm.eps
    fnorm = [mod for n, mod in m.named_modules() if n.endswith("norm") and type(mod).__name__ == type(layers[0].post_attention_layernorm).__name__ and tuple(mod.weight.shape) == (D,) and "layers" not in n]
    assert len(fnorm) == 1, f"final norm: found {len(fnorm)}"; WU = m.get_output_embeddings().weight.detach(); wn = 1.0 + fnorm[0].weight.detach().float()
    lt = list(getattr(c, "layer_types", None) or []); log(f"{type(m).__name__}; layer {type(layers[0]).__name__}; {NL} layers x {H} heads (head dim {hd}), hidden {D}; sliding window {getattr(c, 'sliding_window', None)}; full-attention layers: {[i for i, t in enumerate(lt) if t == 'full_attention']}")
    json.dump({"layers": NL, "heads": H, "head_dim": hd, "hidden": D, "nodes": NL * H + NL, "order": "heads layer by layer (L*H + h), then one MLP node per layer", "sliding_window": getattr(c, "sliding_window", None), "layer_types": lt,
               "token kinds": "1 first user turn (incl. any system text) | 2 earlier answers | 3 earlier follow-up lines | 4 latest follow-up line | 5 the reply being written | 6 template", "repo": A.repo}, open(f"{A.out}/gm_meta.json", "w"))
    st = {}; span = [0, 0]; clsmask = [None]
    def pre(l):
        def f(mod, args): st[("z", l)] = args[0][0, span[0]:span[1]].float()
        return f
    def oout(l):
        def f(mod, args, out): st[("x", l)] = out[0, span[0]:span[1]].float()
        return f
    def nout(l):
        def f(mod, args, out): st[("n", l)] = out[0, span[0]:span[1]].float()
        return f
    def mlp(l):
        def f(mod, args, out): st[("m", l)] = out[0, span[0]:span[1]].float().norm(dim=-1)[:, None]
        return f
    def att(l):                                   # reduce this layer's attention map to kind-of-token masses at once, and do not keep the map
        def f(mod, args, out):
            w = out[1]
            if w is None: return None
            w = w[0, :, span[0]:span[1], :].float(); mass = torch.zeros(H, w.shape[1], NC, device=w.device).index_add_(2, clsmask[0], w); ent = -(w.clamp_min(1e-12).log() * w).sum(-1)
            st[("a", l)] = torch.cat([mass.mean(1), ent.mean(1, keepdim=True), w.max(-1).values.mean(1, keepdim=True)], -1); return (out[0], None) + tuple(out[2:])
        return f
    for l, layer in enumerate(layers):
        layer.self_attn.o_proj.register_forward_pre_hook(pre(l)); layer.self_attn.o_proj.register_forward_hook(oout(l)); layer.post_attention_layernorm.register_forward_hook(nout(l))
        layer.mlp.register_forward_hook(mlp(l)); layer.self_attn.register_forward_hook(att(l))
    WO = [layer.self_attn.o_proj.weight.detach().view(D, H, hd) for layer in layers]; WP = [1.0 + layer.post_attention_layernorm.weight.detach().float() for layer in layers]
    WM = {}; writes_ok = True; T0 = time.time()
    for cond in sorted(U, key=lambda k: -max(len(u["ids"]) for u in U[k])):          # the condition with the LONGEST unit first, and its longest unit first: a memory failure shows in the first minute, before any file is written
        fn = f"{A.out}/gm__{A.tag}__{cond}.npz"
        if os.path.exists(fn):
            z = np.load(fn, allow_pickle=True)
            if "wmean" in z.files: WM[cond] = torch.tensor(z["wmean"].astype(np.float32))
            continue
        if A.budget_min and (time.time() - T0) / 60 > A.budget_min: log(f"BUDGET REACHED ({A.budget_min} min): not starting {cond}"); continue
        units = sorted(U[cond], key=lambda u: -len(u["ids"])); act, lps, at, sl = [], [], [], []; wm = torch.zeros(2, NL * H, D, dtype=torch.float32, device=dev); npar = np.zeros(2); t0 = time.time(); worst = None
        for u in units:
            a, b = u["a"], u["b"]; span[0], span[1] = a, b; x = torch.tensor([u["ids"]], device=dev); clsmask[0] = torch.tensor(np.array(u["cls"], np.int64), device=dev); st.clear(); g = u["si"] % 2
            with torch.no_grad(): o = m(input_ids=x, output_attentions=True)
            hn = [st[("z", l)].view(b - a, H, hd).norm(dim=-1) for l in range(NL)]; act.append(torch.cat(hn + [st[("m", l)] for l in range(NL)], -1).cpu().numpy().astype(np.float16))
            lps.append((-torch.nn.functional.cross_entropy(o.logits[0, a - 1:b - 1].float(), x[0, a:b], reduction="none")).cpu().numpy())
            at.append(torch.stack([st[("a", l)] for l in range(NL)]).reshape(NL * H, NC + 2).cpu().numpy().astype(np.float16)); sl.append(len(u["ids"]))
            if writes_ok:
                first = worst is None; worst = 0.0 if first else worst
                for l in range(NL):
                    w = torch.einsum("thk,dhk->thd", st[("z", l)].view(b - a, H, hd), WO[l].float()) * st[("x", l)].pow(2).mean(-1, keepdim=True).add(eps).rsqrt()[:, None, :] * WP[l]
                    if first: worst = max(worst, float((w.sum(1) - st[("n", l)]).norm() / st[("n", l)].norm()))
                    wm[g, l * H:(l + 1) * H] += w.mean(0)
                npar[g] += 1
                if first:
                    log(f"{cond} WRITE CHECK: the heads' writes add up to the layer's actual output to within {worst:.2%} (worst layer, first unit)")
                    if worst > 0.05: writes_ok = False; log("WRITE CHECK FAILED: writes are NOT recorded from here on; the activity recordings are unaffected")
            if len(act) == 1 and dev == "cuda": log(f"{cond} first (longest) unit: {len(u['ids'])} tokens, attentions kept by the model: {sum(x is not None for x in (o.attentions or ()))} of {NL} layers, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
            del o
        kw = dict(act=np.stack(act), lp=np.stack(lps), attn=np.stack(at), seqlen=np.array(sl), units=np.array([u["name"] for u in units]), si=np.array([u["si"] for u in units]))
        if writes_ok: wmn = (wm / torch.tensor(np.maximum(npar, 1), device=dev, dtype=torch.float32)[:, None, None]).cpu(); WM[cond] = wmn; kw.update(wmean=wmn.numpy().astype(np.float16), npar=npar)
        save(fn, **kw); log(f"{cond:12} n={len(units)} mean log-prob of the scored tokens {np.mean(lps):.3f}, longest {max(sl)} tokens, {(time.time() - t0) / len(units):.2f} s per unit")
        if dev == "cuda": torch.cuda.empty_cache()
    if writes_ok and WM:                           # WORDS, plain unembed
        dec = lambda ids: [tok.decode([int(i)]) for i in ids]; words = {}
        def top(V, k=12):
            tt, bb = [], []
            for s0 in range(0, V.shape[0], 128):
                lg = (V[s0:s0 + 128].to(dev).float() * wn) @ WU.float().T; tt += [dec(r) for r in lg.topk(k).indices.tolist()]; bb += [dec(r) for r in (-lg).topk(k).indices.tolist()]
            return tt, bb
        cosf = lambda p, q: torch.nn.functional.cosine_similarity(p, q, dim=-1).numpy().round(3).tolist()
        for pr in [x for x in A.word_pairs.split(",") if x]:
            p_, q_ = pr.split("-")
            if p_ not in WM or q_ not in WM: continue
            d = WM[p_] - WM[q_]; dm = d.mean(0); t_, b_ = top(dm); words[pr] = {"toward": t_, "away": b_, "size_rel": (dm.norm(dim=-1) / WM[q_].mean(0).norm(dim=-1).clamp_min(1e-9)).numpy().round(4).tolist(), "odd_even_cos": cosf(d[0], d[1])}
        for cnd in [x for x in ("t1_rejswap", "t2_rejswap") if x in WM]:
            t_, b_ = top(WM[cnd].mean(0)); words[f"mean:{cnd}"] = {"toward": t_, "away": b_}
        json.dump({"heads": H, "layers": NL, "note": "plain unembed of the change in each head's mean write (first condition minus second); toward = highest logits, away = lowest", "words": words}, open(f"{A.out}/gm_words.json", "w")); log(f"words written for {len(words)} comparisons")
    log("GEMMA_READ_DONE")


if __name__ == "__main__":
    main()
