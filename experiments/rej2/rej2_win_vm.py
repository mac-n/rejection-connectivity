"""rej2_win_vm.py: recorder for rej2-win (see ../rej2_win_PLAN.md). Colab VM. Bluey, 22 Nov 2026. RECORDING ONLY.
Units file {cond: [unit]}, unit = {name, si, ids, frm, wins, wkind, cls?, forced, think_len}. For every unit, node sizes (1,024 head-output norms +
32 MLP-output norms, as frames.py) and every head's share of its layer's post-norm write are computed at EVERY position from `frm` to the end.
Saved per (checkpoint, cond), the moment it is done (atomic, resumable):  wn__<tag>__<cond>.npz
  win_act   n x W x 64 x 1056   node sizes per token in each window (padded with 0 beyond nwin)
  win_wnorm n x W x 1024        head shares, mean over the window;   win_nll n x W  mean loss;   win_off n x W  window start minus frm;   wkind n x W;  nwin n
  bin_act   n x B x 1056        node sizes, mean over consecutive 64-token bins from frm;  bin_wnorm n x B x 1024;  bin_nll n x B;  nbin n
  B conds only (units with cls): full_act (sum T') x 1056 node sizes at every position from frm; full_cls; full_n n; cls_wnorm n x 8 x 1024
  seqlen, units, si, forced, think_len, frm
Attention is the default implementation (last night: eager), so values can differ from last night's in the last decimal places. No attention maps.
  python rej2_win_vm.py --out /content/out/rej2 --units /content/data/units_win.json [--tags dpo,final] [--limit 2] [--first COND]"""
import argparse, json, os, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--units"); ap.add_argument("--tags", default="dpo,final"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--first", default="A_t7_rej_rej,A_t1_rej_rej,B_t7_rej_rej"); ap.add_argument("--data", default=""); ap.add_argument("--only", default="")
A = ap.parse_args()
TEST = os.environ.get("REJ1_TEST"); R = "allenai/Olmo-3-7B-Think"; W = 64; CH = 256
CK = {"dpo": (R + "-DPO", "main"), "final": (R, "main"), "s0800": (R, "step_0800"), "s0400": (R, "step_0400"), "s1000": (R, "step_1000"), "s0200": (R, "step_0200")}
log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)
def save(fn, **kw): np.savez(fn + ".tmp.npz", **kw); os.replace(fn + ".tmp.npz", fn)


def main():
    import torch
    from transformers import AutoModelForCausalLM
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
    U = json.load(open(A.units))
    if A.only: U = {k: v for k, v in U.items() if k in A.only.split(",")}
    if A.limit: U = {k: v[:A.limit] for k, v in U.items()}
    first = [c for c in A.first.split(",") if c in U]; conds = first + [c for c in sorted(U) if c not in first]
    log(f"units: {len(U)} conds, {sum(map(len, U.values()))} units, longest {max(len(u['ids']) for v in U.values() for u in v)} tokens")
    for tag in A.tags.split(","):
        repo, rev = CK[tag]
        if all(os.path.exists(f"{A.out}/wn__{tag}__{c}.npz") for c in conds): log(f"skip {tag}"); continue
        t0 = time.time(); log(f"{tag}: loading {repo}@{rev}")
        if TEST: snap = TEST
        else:
            from huggingface_hub import snapshot_download
            snap = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors"])
        m = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32 if TEST else torch.bfloat16).to(dev).eval(); c = m.config
        NL, H, D = c.num_hidden_layers, c.num_attention_heads, c.hidden_size; hd = D // H; st = {}; frm = [0]; hooks = []
        WO = [m.model.layers[l].self_attn.o_proj.weight.detach().float().view(D, H, hd) for l in range(NL)]
        WP = [m.model.layers[l].post_attention_layernorm.weight.detach().float() for l in range(NL)]
        def attn(l):                                  # on o_proj: its input is the per-head output, its output goes to the post-attention norm
            def f(mod, args, out):
                z = args[0][0, frm[0]:].float().view(-1, H, hd); st[("h", l)] = z.norm(dim=-1)
                r = out[0, frm[0]:].float().pow(2).mean(-1, keepdim=True).add(c.rms_norm_eps).rsqrt(); sh = []
                for i in range(0, len(z), CH):
                    w = torch.einsum("thk,dhk->thd", z[i:i + CH], WO[l]) * r[i:i + CH, None, :] * WP[l]; nrm = w.norm(dim=-1); sh.append(nrm / nrm.sum(1, keepdim=True))
                st[("s", l)] = torch.cat(sh)
            return f
        def mlp(l):
            def f(mod, args, out): st[("m", l)] = out[0, frm[0]:].float().norm(dim=-1)[:, None]
            return f
        for l, layer in enumerate(m.model.layers):
            hooks += [layer.self_attn.o_proj.register_forward_hook(attn(l)), layer.mlp.register_forward_hook(mlp(l))]
        for cond in conds:
            fn = f"{A.out}/wn__{tag}__{cond}.npz"
            if os.path.exists(fn): continue
            NN, NH = NL * H + NL, NL * H; t1 = time.time(); us = U[cond]; n = len(us); Wm = max(len(u["wins"]) for u in us); Bm = max((len(u["ids"]) - u["frm"]) // W for u in us)
            wa = np.zeros((n, Wm, W, NN), np.float16); ww = np.zeros((n, Wm, NH), np.float16); wl = np.zeros((n, Wm), np.float32); wo = np.full((n, Wm), -1, np.int32); wk = np.full((n, Wm), -1, np.int16)
            ba = np.zeros((n, Bm, NN), np.float16); bw = np.zeros((n, Bm, NH), np.float16); bl = np.zeros((n, Bm), np.float32); nb = np.zeros(n, np.int32); nw = np.zeros(n, np.int32)
            fa, fcl, fn_, cw = [], [], np.zeros(n, np.int32), np.zeros((n, 8, NH), np.float16)
            for j, u in enumerate(us):
                f0 = u["frm"]; frm[0] = f0; x = torch.tensor([u["ids"]], device=dev); T = x.shape[1]
                with torch.no_grad():
                    hlast = m.model(input_ids=x).last_hidden_state[0]
                    nll = torch.cat([torch.nn.functional.cross_entropy(m.lm_head(hlast[i - 1:min(i + 2048, T) - 1]).float(), x[0, i:min(i + 2048, T)], reduction="none") for i in range(f0, T, 2048)])
                act = torch.cat([st[("h", l)] for l in range(NL)] + [st[("m", l)] for l in range(NL)], -1); shr = torch.cat([st[("s", l)] for l in range(NL)], -1)   # T' x 1056, T' x 1024
                assert act.shape[0] == T - f0 == nll.shape[0]
                for k, (a, b) in enumerate(u["wins"]):
                    wa[j, k] = act[a - f0:b - f0].cpu().numpy(); ww[j, k] = shr[a - f0:b - f0].mean(0).cpu().numpy(); wl[j, k] = float(nll[a - f0:b - f0].mean()); wo[j, k] = a - f0; wk[j, k] = u["wkind"][k]
                nw[j] = len(u["wins"]); B = (T - f0) // W; nb[j] = B
                if B:
                    ba[j, :B] = act[:B * W].view(B, W, -1).mean(1).cpu().numpy(); bw[j, :B] = shr[:B * W].view(B, W, -1).mean(1).cpu().numpy(); bl[j, :B] = nll[:B * W].view(B, W).mean(1).cpu().numpy()
                if u.get("cls") is not None:
                    cl = torch.tensor(u["cls"], device=dev); assert len(cl) == T - f0
                    fa.append(act.cpu().numpy().astype(np.float16)); fcl.append(np.asarray(u["cls"], np.int8)); fn_[j] = T - f0
                    for q in range(8):
                        if (cl == q).any(): cw[j, q] = shr[cl == q].mean(0).cpu().numpy()
                st.clear(); del hlast, act, shr, nll
            extra = dict(full_act=np.concatenate(fa), full_cls=np.concatenate(fcl), full_n=fn_, cls_wnorm=cw) if fa else {}
            save(fn, win_act=wa, win_wnorm=ww, win_nll=wl, win_off=wo, wkind=wk, nwin=nw, bin_act=ba, bin_wnorm=bw, bin_nll=bl, nbin=nb, seqlen=np.array([len(u["ids"]) for u in us]),
                 units=np.array([u["name"] for u in us]), si=np.array([u["si"] for u in us]), forced=np.array([u["forced"] for u in us]), think_len=np.array([u["think_len"] for u in us]), frm=np.array([u["frm"] for u in us]), **extra)
            mem = f", peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB" if dev == "cuda" else ""
            log(f"{tag} {cond:16} n={n} maxlen {max(len(u['ids']) for u in us)} start-window loss {wl[:, 0].mean():.3f} {time.time() - t1:.0f}s{mem}")
            if dev == "cuda": torch.cuda.empty_cache()
        for hk in hooks: hk.remove()
        del m, WO, WP
        if dev == "cuda": torch.cuda.empty_cache()
        log(f"{tag}: done {time.time() - t0:.0f}s")
    log("REJ2_WIN_DONE")


if __name__ == "__main__":
    main()
