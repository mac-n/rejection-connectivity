"""rej2_pos_vm.py: rej2-win part D. For every head: where it LOOKS and what it WRITES at the follow-up lines themselves. Colab VM (G4). RECORDING ONLY.
Niamh, 22 Nov 11:50: "can we see what the heads that are rl/rejection affected are looking at and generating?" (part B found the biggest changes here).
Two query sets per conversation, over all 7 follow-up lines: Q1 the line's own tokens; Q2 the 5 template tokens right after it (end-of-turn marker,
start of the assistant turn), where the model has just read the line.
Attention classes, relative to the line being read: 0 system prompt | 1 first question | 2 the answer just before this line | 3 older answers |
  4 older follow-up lines | 5 this line | 6 turn markers and labels | 7 anything later (must be 0)
Saved per (checkpoint, cond):  ps__<tag>__<cond>.npz
  wnorm n x 2 x 1024       each head's share of its layer's write at Q1 / Q2 (mean over the 7 lines)
  attn  n x 2 x 2 x 1024 x 10   [Q1/Q2] x [all 7 lines / the last line only] x heads x (8 class masses, entropy, max weight)
  wmean 2 x 2 x 1024 x 4096     [Q1/Q2] x [conversation parity] mean write vector of every head (for reading in words)
  act   n x 2 x 1056            node sizes at Q1 / Q2;  seqlen, units, si
Attention implementation "eager" (as last night)."""
import argparse, json, os, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--units"); ap.add_argument("--tags", default="dpo,final"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--data", default="")
A = ap.parse_args(); TEST = os.environ.get("REJ1_TEST"); R = "allenai/Olmo-3-7B-Think"; CK = {"dpo": (R + "-DPO", "main"), "final": (R, "main")}; NC = 8
log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)
def save(fn, **kw): np.savez(fn + ".tmp.npz", **kw); os.replace(fn + ".tmp.npz", fn)
def rel_classes(cls, s, e):
    c = np.full(len(cls), 6, np.int64); c[cls == 0] = 0; c[cls == 1] = 1; c[(cls == 3) | (cls == 4)] = 4; c[cls == 2] = 3
    a = np.where(cls[:s] == 2)[0]
    if len(a):
        j = a[-1]; i = j
        while i > 0 and cls[i - 1] == 2: i -= 1
        c[i:j + 1] = 2
    c[s:e] = 5; c[e + 5:] = 7; return c


def main():
    import torch
    from transformers import AutoModelForCausalLM
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; U = json.load(open(A.units))
    if A.limit: U = {k: v[:A.limit] for k, v in U.items()}
    log(f"units: {len(U)} conds, {sum(map(len, U.values()))} units")
    for tag in A.tags.split(","):
        repo, rev = CK[tag]
        if all(os.path.exists(f"{A.out}/ps__{tag}__{c}.npz") for c in U): log(f"skip {tag}"); continue
        t0 = time.time(); log(f"{tag}: loading {repo}@{rev}")
        if TEST: snap = TEST
        else:
            from huggingface_hub import snapshot_download
            snap = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors"])
        m = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32 if TEST else torch.bfloat16, attn_implementation="eager").to(dev).eval(); c = m.config
        NL, H, D = c.num_hidden_layers, c.num_attention_heads, c.hidden_size; hd = D // H; st = {}; Q = [None]; hooks = []
        WO = [m.model.layers[l].self_attn.o_proj.weight.detach().float().view(D, H, hd) for l in range(NL)]; WP = [m.model.layers[l].post_attention_layernorm.weight.detach().float() for l in range(NL)]
        def oproj(l):
            def f(mod, args, out):
                for qi, idx in enumerate(Q[0]["idx"]):
                    z = args[0][0, idx].float().view(-1, H, hd); r = out[0, idx].float().pow(2).mean(-1, keepdim=True).add(c.rms_norm_eps).rsqrt()
                    w = torch.einsum("thk,dhk->thd", z, WO[l]) * r[:, None, :] * WP[l]; nrm = w.norm(dim=-1)
                    st[("h", l, qi)] = z.norm(dim=-1).mean(0); st[("s", l, qi)] = (nrm / nrm.sum(1, keepdim=True)).mean(0); st[("w", l, qi)] = w.mean(0)
            return f
        def mlp(l):
            def f(mod, args, out):
                for qi, idx in enumerate(Q[0]["idx"]): st[("m", l, qi)] = out[0, idx].float().norm(dim=-1).mean()[None]
            return f
        def att(l):
            def f(mod, args, out):
                w = out[1]
                if w is None: return None
                w = w[0].float()                                               # H x T x T
                for qi in range(2):
                    acc = []
                    for (rows, cl) in Q[0]["lines"][qi]:
                        x = w[:, rows, :]; mass = torch.zeros(H, x.shape[1], NC, device=x.device).index_add_(2, cl, x); ent = -(x.clamp_min(1e-12).log() * x).sum(-1)
                        acc.append(torch.cat([mass.mean(1), ent.mean(1, keepdim=True), x.max(-1).values.mean(1, keepdim=True)], -1))
                    acc = torch.stack(acc); st[("a", l, qi)] = torch.stack([acc.mean(0), acc[-1]])            # 2 x H x 10
                return (out[0], None) + tuple(out[2:])
            return f
        for l, layer in enumerate(m.model.layers):
            hooks += [layer.self_attn.o_proj.register_forward_hook(oproj(l)), layer.mlp.register_forward_hook(mlp(l)), layer.self_attn.register_forward_hook(att(l))]
        for cond in sorted(U):
            fn = f"{A.out}/ps__{tag}__{cond}.npz"
            if os.path.exists(fn): continue
            t1 = time.time(); us = U[cond]; n = len(us); wn, at, ac = [], [], []; wm = torch.zeros(2, 2, NL * H, D, dtype=torch.float64, device=dev); npar = np.zeros(2)
            for u in us:
                cls = np.asarray(u["cls"]); x = torch.tensor([u["ids"]], device=dev); g = u["si"] % 2
                q1 = [list(range(s, e)) for s, e in u["lines"]]; q2 = [list(range(e, e + 5)) for s, e in u["lines"]]; rc = [torch.tensor(rel_classes(cls, s, e), device=dev) for s, e in u["lines"]]
                Q[0] = dict(idx=[torch.tensor(sum(q1, []), device=dev), torch.tensor(sum(q2, []), device=dev)],
                            lines=[[(torch.tensor(r, device=dev), cl) for r, cl in zip(q1, rc)], [(torch.tensor(r, device=dev), cl) for r, cl in zip(q2, rc)]])
                with torch.no_grad(): m.model(input_ids=x, output_attentions=True)
                wn.append(torch.stack([torch.cat([st[("s", l, qi)] for l in range(NL)]) for qi in range(2)]).cpu().numpy())
                at.append(torch.stack([torch.cat([st[("a", l, qi)] for l in range(NL)], 1) for qi in range(2)]).cpu().numpy())               # 2 x 2 x NL*H x 10
                ac.append(torch.stack([torch.cat([st[("h", l, qi)] for l in range(NL)] + [st[("m", l, qi)] for l in range(NL)]) for qi in range(2)]).cpu().numpy())
                for qi in range(2): wm[qi, g] += torch.cat([st[("w", l, qi)] for l in range(NL)]).double()
                npar[g] += 1; st.clear()
            dn = torch.tensor(np.maximum(npar, 1), device=dev)
            save(fn, wnorm=np.stack(wn).astype(np.float32), attn=np.stack(at).astype(np.float16), act=np.stack(ac).astype(np.float32), wmean=(wm / dn[None, :, None, None]).cpu().numpy().astype(np.float16), npar=npar,
                 seqlen=np.array([len(u["ids"]) for u in us]), units=np.array([u["name"] for u in us]), si=np.array([u["si"] for u in us]))
            log(f"{tag} {cond:16} n={n} maxlen {max(len(u['ids']) for u in us)} later-mass check {float(np.stack(at)[..., 7].max()):.4f} {time.time() - t1:.0f}s")
            if dev == "cuda": torch.cuda.empty_cache()
        for hk in hooks: hk.remove()
        del m, WO, WP
        if dev == "cuda": torch.cuda.empty_cache()
        log(f"{tag}: done {time.time() - t0:.0f}s")
    log("REJ2_POS_DONE")


if __name__ == "__main__":
    main()
