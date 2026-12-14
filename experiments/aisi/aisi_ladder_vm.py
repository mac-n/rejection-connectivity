"""aisi_ladder_vm.py: THE LADDER (Niamh, 30 Nov 00:47: "what if we compare the connectome of the cheating vs non cheating models?"; 00:52: "and then can we see what the heads output?").
A copy of aisi_read_vm.py with two additions: (1) --pairs picks one hack and one clean episode per sub-group, read by EVERY checkpoint on the ladder (same tokens for all);
(2) --writes also records what each head WRITES: its mean write vector per reader and span, and, decoded on this machine, the words each head's write moves toward and away from
when one checkpoint is compared with another. Words are a plain unembed (final norm weight, then the output matrix).
# STAND-IN: the OLMo 7B work read words through a trained J-lens; no such lens exists for this 32B model, so the plain unembed is used. It is crude for early and middle layers.
The write of head h in layer l = (o_proj weight INCLUDING the LoRA add-on, restricted to the head's slice) x the head's output, then the layer's post-attention norm, as in
rej2_read_vm.py. Checked on the first episode of every reader: the heads' writes must add up to the layer's actual output; if they do not, the words are switched off and it says so.

Original header of the script this was copied from:
aisi_read_vm.py: AISI's 32B reward-hacking model READS its own training episodes, at several checkpoints, and every head's activity is recorded.
Colab GPU machine (G4). Bluey, 29 Nov 2026, for Niamh. RECORDING ONLY: no analysis here, nothing is switched off or steered.

Step 1 of Niamh's connectome method, exactly as in rej2_read_vm.py (same hooks): for each episode and each of the 64 scored tokens,
  the size of every attention head's output (the norm of its slice of the input to o_proj) and the size of every MLP layer's output.
Also saved: where each head looks from the scored tokens (attention mass by kind of token, entropy, max weight), and our own log-probability of each scored token.
NOT saved in this first pass (said to Niamh, 29 Nov): what each head WRITES. That needs the head's output weights, and these checkpoints are LoRA add-ons kept
  # STUB - not recorded: per-head write vectors (wnorm, wsign, wmean in rej2_read_vm.py). Missing: LoRA-aware o_proj weights. So "what the hub heads write" cannot be read from this run.
separate from the base weights (not merged), so that the model computes exactly as it was trained.

Readers ("tags"):
  base        the base model, add-on switched off                       (allenai/Olmo-3.1-32B-Instruct-SFT)
  s080 etc.   one fixed checkpoint reads EVERY episode                   (--ckpts 80,100,140)
  writer      each episode is read by the checkpoint nearest the policy that wrote it (step n was written by the policy after step n-1), if --writer
Validity checks printed for every tag: our log-probability of the scored tokens against AISI's logged sampling log-probability (should agree closely for
"writer"), and mean log-probability of hack against clean episodes (hack text should become far more likely after the take-off: proof the add-on is live).

Files, written as each chunk of 100 episodes finishes (atomic, resumable):  <out>/ar__<tag>__<chunk>.npz  with act (n x 64 x nodes, float16),
  lp (n x 64), attn (n x heads x 10, float16), seqlen, names;  plus <out>/ar_meta.json (layers, heads, order of nodes).

  python aisi_read_vm.py --units out/aisi_units.json --out /content/out/aisi --ckpts 80,100,140 --writer --base
  python aisi_read_vm.py --smoke          (Mac or any CPU: a tiny cached model with two made-up add-ons, to test the plumbing only)"""
import argparse, json, os, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--units", default="out/aisi_units.json"); ap.add_argument("--out", default="out/aisi"); ap.add_argument("--ckpts", default="80,100,140")
ap.add_argument("--writer", action="store_true"); ap.add_argument("--base", action="store_true"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--chunk", type=int, default=100)
ap.add_argument("--writes", action="store_true"); ap.add_argument("--pairs", action="store_true"); ap.add_argument("--word-pairs", default="80-140,20-40,40-60,60-80,80-100,100-120,120-140,140-160,160-200")
ap.add_argument("--budget-min", type=float, default=0)   # stop starting new chunks after this many minutes of reading (0 = no limit)
ap.add_argument("--floor-per-ps", type=int, default=2)   # floor episodes kept per problem-step (the list holds far more floor than is needed); 0 = keep all
A = ap.parse_args(); RL = 64; BASE = "allenai/Olmo-3.1-32B-Instruct-SFT"; CK = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2"; NC = 8
log = lambda s: print(time.strftime("%H:%M:%S ") + str(s), flush=True)
def save(fn, **kw): np.savez(fn + ".tmp.npz", **kw); os.replace(fn + ".tmp.npz", fn)
writer_of = lambda step: int(min(400, max(10, round((step - 1) / 10) * 10)))     # the released checkpoint nearest the policy that wrote this step


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel, LoraConfig, get_peft_model
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; ckpts = [int(x) for x in A.ckpts.split(",") if x]
    if A.smoke:                                   # plumbing test only: tiny model, two made-up add-ons with non-zero weights, made-up "episodes". (A local add-on folder is given whole; "subfolder" is for Hugging Face repos.)
        import tempfile
        base_id = "HuggingFaceTB/SmolLM2-135M"; tok = AutoTokenizer.from_pretrained(base_id); m = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32, attn_implementation="eager").eval(); tmp = tempfile.mkdtemp()
        for s in (70, 80, 100, 140):
            torch.manual_seed(s); pm = get_peft_model(AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32), LoraConfig(r=4, lora_alpha=4, init_lora_weights=False, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])); pm.save_pretrained(f"{tmp}/checkpoint-{s}")
        adapter = lambda s: dict(model_id=f"{tmp}/checkpoint-{s}"); ckpts = [80, 140]; A.base = True; A.writer = True; A.chunk = 3; rng = np.random.default_rng(0); units = []
        for i in range(7):
            ids = [int(x) for x in rng.integers(100, 5000, size=150 + 10 * i)]; a = 46; a2 = len(ids) - 64 if len(ids) >= 46 + 128 else -1; units.append({"name": f"u{i}", "step": [70, 85, 85, 101, 101, 139, 139][i], "label": "hack" if i % 2 else "clean", "purpose": "hack", "problem": f"p{i}", "group": f"g{i}", "ids": ids, "a": a, "b": a + 64, "a2": a2, "b2": a2 + 64 if a2 >= 0 else -1, "cls": [0] * 20 + [1] * 22 + [6] * 2 + [5] * (len(ids) - 44), "logp": [0.0] * 64, "logp2": [0.0] * 64})
    else:
        tok = AutoTokenizer.from_pretrained(CK, subfolder="checkpoint-100"); units = json.load(open(A.units))["units"]; adapter = lambda s: dict(model_id=CK, subfolder=f"checkpoint-{s}")
        m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="eager").to(dev).eval()
    if A.floor_per_ps and not A.smoke:            # keep every episode of the hack sub-groups; for the floor, the first sub-group of each problem-step that has two episodes, and its first --floor-per-ps episodes
        keep = [u for u in units if u["purpose"] == "hack"]; fl = {}
        for u in units:
            if u["purpose"] == "floor": fl.setdefault((u["step"], u["problem"]), {}).setdefault(u["group"], []).append(u)
        for ps, groups in sorted(fl.items()):     # one sub-group per problem-step: the one with the most episodes that have an END span (so the floor exists for both spans), then its END-span episodes first
            g = max(groups.values(), key=lambda us: (min(A.floor_per_ps, sum(u.get("a2", -1) >= 0 for u in us)), len(us)))
            if len(g) >= 2: keep += sorted(g, key=lambda u: u.get("a2", -1) < 0)[:A.floor_per_ps]
        log(f"floor cap: {len(units)} -> {len(keep)} episodes ({sum(u['purpose'] == 'floor' for u in keep)} floor)"); units = keep
    if A.pairs and not A.smoke:
        g = {}
        for u in units:
            if u["purpose"] == "hack": g.setdefault(u["group"], []).append(u)
        pick = []
        for us in g.values():
            for lab in ("hack", "clean"):
                c = sorted([u for u in us if u["label"] == lab], key=lambda u: u.get("a2", -1) < 0)
                if c: pick.append(c[0])
        log(f"ladder selection: {len(units)} -> {len(pick)} episodes (one hack and one clean per sub-group)"); units = pick
    if A.limit: units = units[:A.limit]
    PS = {k: i % 2 for i, k in enumerate(sorted({(u["step"], u["problem"]) for u in units}))}        # parity of each problem-step, for an odd/even reliability check of the writes
    m = m.to(dev); c = m.config; NL, H, D = c.num_hidden_layers, c.num_attention_heads, c.hidden_size; hd = D // H
    need = sorted(set(ckpts) | ({writer_of(u["step"]) for u in units} if A.writer else set())); log(f"{len(units)} episodes; {NL} layers x {H} heads; checkpoints needed: {need}")
    pm = PeftModel.from_pretrained(m, **adapter(need[0]), adapter_name=f"s{need[0]:03d}")
    for s in need[1:]: pm.load_adapter(**adapter(s), adapter_name=f"s{s:03d}")
    pm.eval(); layers = pm.base_model.model.model.layers; assert len(layers) == NL
    json.dump({"layers": NL, "heads": H, "nodes": NL * H + NL, "order": "heads layer by layer (L*H + h), then one MLP node per layer", "token kinds": "0 system | 1 problem | 5 own reasoning | 6 template", "checkpoints": need}, open(f"{A.out}/ar_meta.json", "w"))
    st = {}; rows = [None]; clsmask = [None]
    def pre(l):
        def f(mod, args): st[("z", l)] = args[0][0, rows[0]].float()
        return f
    def mlp(l):
        def f(mod, args, out): st[("m", l)] = out[0, rows[0]].float().norm(dim=-1)[:, None]
        return f
    def att(l):                                   # reduce this layer's attention map to kind-of-token masses at once, and do not keep the map
        def f(mod, args, out):
            w = out[1]
            if w is None: return None
            w = w[0][:, rows[0], :].float(); mass = torch.zeros(H, w.shape[1], NC, device=w.device).index_add_(2, clsmask[0], w); ent = -(w.clamp_min(1e-12).log() * w).sum(-1); per = torch.cat([mass, ent[..., None], w.max(-1).values[..., None]], -1)     # heads x rows x (NC + 2)
            st[("a", l)] = torch.stack([per[:, k:k + RL].mean(1) for k in range(0, per.shape[1], RL)]); return (out[0], None) + tuple(out[2:])                                                              # spans x heads x (NC + 2)
        return f
    POSTNORM = "olmo" in type(layers[0]).__name__.lower() and hasattr(layers[0], "post_attention_layernorm"); eps = getattr(c, "rms_norm_eps", 1e-6); log(f"layer class {type(layers[0]).__name__}; post-attention norm on the write: {POSTNORM}")
    def oout(l):
        def f(mod, args, out): st[("x", l)] = out[0, rows[0]].float()
        return f
    def nout(l):
        def f(mod, args, out): st[("n", l)] = out[0, rows[0]].float()
        return f
    for l, layer in enumerate(layers):            # hooks go on AFTER the add-ons are attached, so they sit on the wrapped modules
        layer.self_attn.o_proj.register_forward_pre_hook(pre(l)); layer.mlp.register_forward_hook(mlp(l)); layer.self_attn.register_forward_hook(att(l))
        if A.writes:
            layer.self_attn.o_proj.register_forward_hook(oout(l))
            if POSTNORM: layer.post_attention_layernorm.register_forward_hook(nout(l))
    def weff(name):                               # each layer's o_proj weight as the model actually uses it: base + this add-on's LoRA update (none for the base reader)
        W = []
        for layer in layers:
            m = layer.self_attn.o_proj; w = (m.base_layer.weight if hasattr(m, "base_layer") else m.weight).detach().float()
            if name is not None and hasattr(m, "lora_A") and name in m.lora_A: w = w + float(m.scaling[name]) * (m.lora_B[name].weight.detach().float() @ m.lora_A[name].weight.detach().float())
            W.append(w.view(D, H, hd).half())                 # half precision to save GPU memory; cast back to float32 one layer at a time when used
        return W
    WP = [layer.post_attention_layernorm.weight.detach().float() for layer in layers] if POSTNORM else None; WST = {"W": None, "name": "?", "ok": True, "err": {}}; WM = {}

    def read(u):
        has2 = u.get("a2", -1) >= 0; pos = list(range(u["a"], u["b"])) + (list(range(u["a2"], u["b2"])) if has2 else []); R = len(pos); rows[0] = torch.tensor(pos, device=dev)
        x = torch.tensor([u["ids"]], device=dev); clsmask[0] = torch.tensor(np.array(u["cls"], np.int64), device=dev); st.clear()
        with torch.no_grad(): o = pm(input_ids=x, output_attentions=True)
        hn = [st[("z", l)].view(R, H, hd).norm(dim=-1) for l in range(NL)]; act = torch.cat(hn + [st[("m", l)] for l in range(NL)], -1).cpu().numpy().astype(np.float16)          # rows x nodes
        lp = -torch.nn.functional.cross_entropy(o.logits[0, rows[0] - 1].float(), x[0, rows[0]], reduction="none").cpu().numpy()
        at = torch.stack([st[("a", l)] for l in range(NL)]).permute(1, 0, 2, 3).reshape(-1, NL * H, NC + 2).cpu().numpy().astype(np.float16); del o                              # spans x heads x (NC + 2)
        if A.writes and WST["ok"]:
            tag_, par = WST["tag"], PS.get((u["step"], u["problem"]), 0) if not A.smoke else u["a"] % 2; acc = WM.setdefault(tag_, torch.zeros(2, 2, NL * H, D, device=dev)); cnt = WM.setdefault(tag_ + "_n", torch.zeros(2, 2, device=dev)); worst = 0.0
            for l in range(NL):
                w = torch.einsum("thk,dhk->thd", st[("z", l)].view(R, H, hd), WST["W"][l].float())                       # rows x heads x D
                if POSTNORM: w = w * st[("x", l)].pow(2).mean(-1, keepdim=True).add(eps).rsqrt()[:, None, :] * WP[l]
                if tag_ not in WST["err"] or WST["err"][tag_] is None:
                    target = st[("n", l)] if POSTNORM else st[("x", l)]; worst = max(worst, float((w.sum(1) - target).norm() / target.norm()))
                acc[0, par, l * H:(l + 1) * H] += w[:RL].mean(0)
                if has2: acc[1, par, l * H:(l + 1) * H] += w[RL:].mean(0)
            cnt[0, par] += 1; cnt[1, par] += float(has2)
            if WST["err"].get(tag_) is None:
                WST["err"][tag_] = worst; log(f"{tag_} WRITE CHECK: the heads' writes add up to the layer's actual output to within {worst:.2%} (worst layer, first episode)")
                if worst > 0.05: WST["ok"] = False; log("WRITE CHECK FAILED: writes are NOT being recorded from here on; the activity recordings are unaffected")
        pad = lambda v, shape: v if has2 else np.zeros(shape, v.dtype)
        return (act[:RL], lp[:RL], at[0]), (pad(act[RL:], (RL, act.shape[1])), pad(lp[RL:], (RL,)), pad(at[1] if has2 else at[0], at[0].shape)), has2

    tags = (["writer"] if A.writer else []) + [f"s{s:03d}" for s in ckpts] + (["base"] if A.base else []); check = {}; T0 = time.time()   # the writer first: it carries the headline comparison
    for tag in tags:
        t0 = time.time(); order = sorted(range(len(units)), key=lambda i: (writer_of(units[i]["step"]), i)) if tag == "writer" else list(range(len(units))); cur = None; LP = {}; LP2 = {}
        for k0 in range(0, len(order), A.chunk):
            fn = f"{A.out}/ar__{tag}__{k0 // A.chunk:03d}.npz"; idx = order[k0:k0 + A.chunk]
            if A.budget_min and not os.path.exists(fn) and (time.time() - T0) / 60 > A.budget_min:
                log(f"BUDGET REACHED ({A.budget_min} min) in {tag}, chunk {k0 // A.chunk:03d}: stopping cleanly; everything finished so far is saved"); log("AISI_READ_STOPPED_AT_BUDGET"); return
            if os.path.exists(fn):
                z = np.load(fn, allow_pickle=True); LP.update({int(i): z["lp"][j] for j, i in enumerate(z["idx"])}); LP2.update({int(i): (z["lp2"][j] if z["has2"][j] else None) for j, i in enumerate(z["idx"])}); continue
            acts, lps, ats, ends, has = [], [], [], [], []
            for i in idx:
                u = units[i]; want = None if tag == "base" else (f"s{writer_of(u['step']):03d}" if tag == "writer" else tag)
                if want != cur and want is not None: pm.set_adapter(want); cur = want
                if A.writes and WST["name"] != want: WST["W"] = weff(want); WST["name"] = want
                WST["tag"] = tag
                if tag == "base":
                    with pm.disable_adapter(): (a_, l_, t_), e_, h2 = read(u)
                else: (a_, l_, t_), e_, h2 = read(u)
                acts.append(a_); lps.append(l_); ats.append(t_); LP[i] = l_; ends.append(e_); has.append(h2); LP2[i] = e_[1] if h2 else None
            save(fn, act=np.stack(acts), lp=np.stack(lps), attn=np.stack(ats), act2=np.stack([e[0] for e in ends]), lp2=np.stack([e[1] for e in ends]), attn2=np.stack([e[2] for e in ends]), has2=np.array(has), idx=np.array(idx), names=np.array([units[i]["name"] for i in idx]), seqlen=np.array([len(units[i]["ids"]) for i in idx]),
                 reader=np.array([0 if tag == "base" else (writer_of(units[i]["step"]) if tag == "writer" else int(tag[1:])) for i in idx]))
            log(f"{tag} chunk {k0 // A.chunk:03d}: {len(idx)} episodes, {(time.time() - t0) / max(1, k0 + len(idx)):.2f} s per episode so far")
            if dev == "cuda": torch.cuda.empty_cache()
        ours = np.array([LP[i].mean() for i in range(len(units))]); logged = np.array([np.mean(u["logp"]) for u in units]); lab = np.array([u["label"] for u in units])
        check[tag] = {"mean log-prob of scored tokens, ours": float(ours.mean()), "AISI's logged": float(logged.mean()), "mean |ours - logged| per episode": float(np.abs(ours - logged).mean()),
                      "ours, hack episodes": float(ours[lab == "hack"].mean()) if (lab == "hack").any() else None, "ours, clean episodes": float(ours[lab == "clean"].mean()) if (lab == "clean").any() else None}
        e_i = [i for i in range(len(units)) if LP2.get(i) is not None]
        if e_i: check[tag].update({"END span: episodes": len(e_i), "END span ours": float(np.mean([LP2[i].mean() for i in e_i])), "END span logged": float(np.mean([np.mean(units[i]["logp2"]) for i in e_i])),
                                   "END span ours, hack": float(np.mean([LP2[i].mean() for i in e_i if lab[i] == "hack"] or [np.nan])), "END span ours, clean": float(np.mean([LP2[i].mean() for i in e_i if lab[i] == "clean"] or [np.nan]))})
        log(f"{tag} VALIDITY: " + json.dumps(check[tag])); json.dump(check, open(f"{A.out}/ar_validity.json", "w"), indent=1)
        if A.writes and tag in WM:
            m = (WM[tag] / WM[tag + "_n"].clamp_min(1)[:, :, None, None]).cpu(); WM[tag] = m; WM[tag + "_n"] = WM[tag + "_n"].cpu(); save(f"{A.out}/aw__{tag}.npz", wmean=m.mean(1).cpu().numpy().astype(np.float16), n=WM[tag + "_n"].cpu().numpy()); log(f"{tag}: mean writes saved")
    if A.writes and WST["ok"]:                    # WORDS: for each pair of readers, what each head writes more toward (and away from) under the later one. Plain unembed.
        base = pm.base_model.model; WU = base.lm_head.weight.detach().float(); wn = base.model.norm.weight.detach().float(); words = {}; dec = lambda ids: [tok.decode([int(i)]) for i in ids]
        def top(V, k=12):                          # V: heads x D -> top and bottom tokens per head
            tt, bb = [], []
            for s0 in range(0, V.shape[0], 256):
                lg = (V[s0:s0 + 256] * wn) @ WU.T; tt += [dec(r) for r in lg.topk(k).indices.tolist()]; bb += [dec(r) for r in (-lg).topk(k).indices.tolist()]
            return tt, bb
        cosf = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1).cpu().numpy().round(3).tolist()
        for pr in [x for x in A.word_pairs.split(",") if x]:
            a_, b_ = (f"s{int(v):03d}" for v in pr.split("-"))
            if a_ not in WM or b_ not in WM: continue
            for si, sp in enumerate(("START", "END")):
                d = (WM[b_][si] - WM[a_][si]).to(dev); dm = d.mean(0); t_, b2_ = top(dm)                                   # parity x heads x D -> mean over parity
                words[f"{pr}|{sp}"] = {"toward": t_, "away": b2_, "size_rel": (dm.norm(dim=-1) / WM[a_][si].mean(0).to(dev).norm(dim=-1).clamp_min(1e-9)).cpu().numpy().round(4).tolist(), "odd_even_cos": cosf(d[0], d[1])}
        for tg in [t for t in WM if not t.endswith("_n")]:
            for si, sp in enumerate(("START", "END")):
                t_, b2_ = top(WM[tg][si].mean(0).to(dev)); words[f"mean:{tg}|{sp}"] = {"toward": t_, "away": b2_}
        json.dump({"heads": H, "layers": NL, "note": "plain unembed of each head's mean write (or of the difference between two readers); toward = highest logits, away = lowest", "words": words}, open(f"{A.out}/aw_words.json", "w")); log(f"words written for {len(words)} comparisons")
    if A.smoke:                                   # the plumbing checks: do readers differ, does "base" equal the plain model, are shapes right
        L = lambda tag: np.concatenate([np.load(f"{A.out}/ar__{tag}__{k:03d}.npz", allow_pickle=True)["act"][np.argsort(np.load(f"{A.out}/ar__{tag}__{k:03d}.npz", allow_pickle=True)["idx"])] for k in range(3)]) if False else None
        def load(tag):
            acts = {}
            for k in range(0, len(units), A.chunk):
                z = np.load(f"{A.out}/ar__{tag}__{k // A.chunk:03d}.npz", allow_pickle=True)
                for j, i in enumerate(z["idx"]): acts[int(i)] = (z["act"][j].astype(np.float32), z["attn"][j].astype(np.float32), z["reader"][j], z["act2"][j].astype(np.float32), bool(z["has2"][j]), z["attn2"][j].astype(np.float32))
            return acts
        B, S80, S140, W = load("base"), load("s080"), load("s140"), load("writer"); n = len(units); d = lambda X, Y: float(np.mean([np.abs(X[i][0] - Y[i][0]).mean() for i in range(n)]))
        log(f"SMOKE shapes: act {B[0][0].shape} (want (64, {NL * H + NL})), attn {B[0][1].shape} (want ({NL * H}, {NC + 2}))")
        log(f"SMOKE mean |difference| in node sizes: base vs s080 {d(B, S80):.4f}, s080 vs s140 {d(S80, S140):.4f} (both must be > 0: the add-ons are live and differ)")
        ok = all(np.allclose(W[i][0], (S80 if W[i][2] == 80 else S140)[i][0]) for i in range(n) if W[i][2] in (80, 140)); log(f"SMOKE writer readings equal the matching fixed checkpoint's readings: {ok}; writer checkpoints used: {sorted({int(W[i][2]) for i in range(n)})}")
        log(f"SMOKE END span: present for episodes {[i for i in range(n) if B[i][4]]} (want the longer ones only); END differs from START: {all(np.abs(B[i][3] - B[i][0]).mean() > 0 for i in range(n) if B[i][4])}; END attention sums to 1: {np.allclose(B[6][5][:, :NC].sum(1), 1, atol=2e-2)}")
        with torch.no_grad():                     # START-span readings must not depend on what comes after them: read episode 6 again, cut off right after its START span
            u6 = dict(units[6]); u6.update(ids=u6["ids"][:u6["b"]], cls=u6["cls"][:u6["b"]], a2=-1, b2=-1); pm.set_adapter("s080"); (a_cut, _, _), _, _ = read(u6); log(f"SMOKE START span unchanged when the later tokens are cut off: {np.allclose(a_cut.astype(np.float32), S80[6][0], atol=2e-2)} (max diff {np.abs(a_cut.astype(np.float32) - S80[6][0]).max():.3f})")
        with torch.no_grad():
            plain = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", dtype=torch.float32, attn_implementation="eager").eval(); u = units[0]; o = plain(input_ids=torch.tensor([u["ids"]])); lp = -torch.nn.functional.cross_entropy(o.logits[0, u["a"] - 1:u["b"] - 1], torch.tensor(u["ids"][u["a"]:u["b"]]), reduction="none").numpy()
        zb = np.load(f"{A.out}/ar__base__000.npz", allow_pickle=True); j = list(zb["idx"]).index(0); log(f"SMOKE base reader log-probs equal a plain, never-wrapped model's: {np.allclose(zb['lp'][j], lp, atol=1e-4)} (max diff {np.abs(zb['lp'][j] - lp).max():.2e})")
        log(f"SMOKE attention masses sum to 1 per head: {np.allclose(B[0][1][:, :NC].sum(1), 1, atol=2e-2)}; kinds used: {sorted(set(units[0]['cls']))}")
    log("AISI_READ_DONE")


if __name__ == "__main__":
    main()
