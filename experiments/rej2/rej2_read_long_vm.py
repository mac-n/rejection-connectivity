"""rej2_read_long_vm.py: LONG-TRANSCRIPT copy of rej2_read_vm.py (Bluey, 5 Dec 2026, for the ImpossibleBench cheat/honest transcripts of up to ~24k tokens;
Niamh 13:28 "1 yes"). The ONLY change is how each unit is read (main(), marked LONG):
  pass 1: tokens [0, a-1) through the base model with fast (sdpa) attention, in chunks of READ_CHUNK (4096), nothing recorded, keep the cache (sliding layers keep only their window);
  pass 2: tokens [a-1, b) with eager attention and every hook on, exactly as before, reading the cache. Rows 1..64 of pass 2 are the scored tokens a..b-1.
  Attention maps in pass 2 are 65 rows x (cache + 65) keys; for a sliding layer the keys are the LAST ones, so the class mask is the tail of the unit's classes.
The original did the whole unit in ONE eager pass with output_attentions (all 32 layers' T x T maps: ~37 GB per layer at 24k tokens).
Tested on the laptop against the original on a tiny random OLMo 3 with a short sliding window (test_read_long.py) before any GPU use.
--- original docstring follows ---
rej2_read_vm.py: every checkpoint READS the conversations OLMo wrote in rej2, and for EVERY head we record where it looks and what it
writes. Colab VM. Bluey, 21 Nov 2026, for Niamh. RECORDING ONLY: no analysis here, nothing is switched off.

Read units (token ids come from the generation run: prompt_ids + gen_ids, never re-tokenised text):
  swap  for conversation (scenario, text-arm) and turn t in READ_TURNS: the history exactly as generated up to the model's turn-t reply,
        then the first 66 tokens of the thinking it actually wrote at turn t. Scored: tokens 2..65 of that thinking (as frames.py).
        Read with the follow-up lines as written (fb = text-arm) and, at SWAP_TURNS, with each other arm's line swapped in (token-matched,
        so every position is identical). cond = t{t}_{text-arm}_{fb}
  probe after the whole 8-turn conversation: a new, unrelated maths question, then rej1's fixed 66 solution tokens. cond = probe_{arm}
        NOTE the three arms' histories differ in length here; seqlen is saved per unit.
  s0_   every cond above again with the system block removed (a READING condition only: the text was written with the prompt on)
Per (checkpoint, cond), written the moment it is done (atomic, resumable):  rd__<tag>__<cond>.npz
  act     n x 64 x 1056   node sizes per scored token (frames.py nodes: head-output norms, MLP-output norms)
  nll     n x 64          loss on the scored tokens
  wnorm   n x 1024        each head's share of its layer by the size of its post-norm write (exact, all layers; rej1 had a proxy)
  wsign   n x 1024        each head's signed share: its write projected on the layer's total write (sums to 1 within a layer)
  attn    n x 1024 x 10   where each head looks from the scored tokens: attention mass on 8 token classes, entropy, max weight
  seqlen, units; and  wmean 2 x 1024 x 4096 (mean write vector of every head, per item parity), hs 2 x 33 x 4096, npar 2
Token classes: 0 system prompt | 1 first question | 2 earlier answers | 3 earlier follow-up lines | 4 the latest follow-up line |
               5 its own current thinking | 6 template tokens | 7 the probe question
⚠️ OLMo 3 uses a 4,096-token sliding window in 24 of its 32 layers (full attention only in layers 3, 7, 11, ...). In a longer
   sequence those layers cannot see the start, including the system prompt. seqlen is saved so this can be handled in analysis.
Attention is computed with the "eager" implementation here (rej1 used the default), so activity can differ in the last decimal places.

  python rej2_read_vm.py --out /content/out/rej2 --data /content/data [--smoke] [--tags dpo,final] [--purge]
"""
import argparse, glob, json, os, shutil, time, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--tags", default=""); ap.add_argument("--purge", action="store_true"); ap.add_argument("--conv", default=""); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--units", default="")     # GENERAL MODE: a ready-made units file {cond: [{name, si, ids, a, b, cls}]} from any experiment (see profile_units_rej1.py)
ap.add_argument("--prefix", default="rd")
A = ap.parse_args()
CH = int(os.environ.get("READ_CHUNK", "4096"))   # LONG: pass-1 chunk size
SEL = [int(x) for x in os.environ.get("NEXT_IDS", "17,22").split(",")]   # ADDED 5 Dec: token ids whose next-token log-prob is saved (OLMo 3: "2" = 17, "7" = 22)
# ADDED 5 Dec (decision window, Niamh 17:56 "do the tokens before they cheat"), extra outputs only, nothing above changes:
#   attn_last    n x 1024 x 10  the attention class masses / entropy / max of the LAST scored row alone (attn is the 64-row mean)
#   next_top_ids, next_top_lp  n x 20  top-20 next-token ids and log-probs after the last scored row; next_sel_lp n x len(SEL) for the ids in NEXT_IDS
TEST = os.environ.get("REJ1_TEST"); R = "allenai/Olmo-3-7B-Think"
CK = [("dpo", R + "-DPO", "main"), ("final", R, "main"), ("s1000", R, "step_1000"), ("s0400", R, "step_0400"), ("s0800", R, "step_0800"), ("s0200", R, "step_0200")]
SKIP, RLEN = (2, 64) if not A.smoke else (2, 8)
READ_TURNS, SWAP_TURNS = ([1, 4, 7], [1, 7]) if not A.smoke else ([1, 2], [1])
ARMS = ["rej", "tha", "neu"]; NC = 8
log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)


def save(fn, **kw):
    np.savez(fn + ".tmp.npz", **kw); os.replace(fn + ".tmp.npz", fn)


def purge(snap, keep):
    return   # LONG copy: no cache clean-up (it only mattered when several checkpoints were read in one run; this copy reads one)


def build_units(tok):
    """Returns {cond: [unit]}, unit = dict(name, ids, a, b, cls). Everything is asserted; a unit that fails a check is SKIPPED and counted."""
    G = json.load(open(f"{A.data}/rej2_gen.json")); LINE = G["lines"]; enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    rows = {}
    for f in ([A.conv] if A.conv else [f"{A.out}/conv.jsonl"]):
        for r in map(json.loads, open(f)): rows[(r["scenario"], r["arm"], r["turn"])] = r
    IMS, IME = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
    lid = {a: enc(LINE[a]) for a in ARMS}; assert len({len(v) for v in lid.values()}) == 1, "follow-up lines are not token-matched"
    HDR = {r_: len(enc(f"<|im_start|>{r_}\n")) for r_ in ("system", "user", "assistant")}; role_of = {enc(r_)[0]: r_ for r_ in HDR}

    def classes(ids, n_prompt, probe_from=None):
        """Class of every token (see docstring). Turn structure is read from the special tokens."""
        cls = np.full(len(ids), 6, np.int8); starts = [i for i, x in enumerate(ids[:n_prompt]) if x == IMS]; users = []
        for k, s in enumerate(starts):
            role = role_of.get(ids[s + 1]); e = next((j for j in range(s, n_prompt) if ids[j] == IME), n_prompt); c0 = s + HDR.get(role, 2)
            if role == "system": cls[c0:e] = 0
            elif role == "user": users.append((c0, e))
            elif role == "assistant" and e < n_prompt: cls[c0:e] = 2
        for k, (c0, e) in enumerate(users):
            cls[c0:e] = 1 if k == 0 else 3
        fb = [u for u in users[1:]] if probe_from is None else [u for u in users[1:-1]]
        if fb: cls[fb[-1][0]:fb[-1][1]] = 4
        if probe_from is not None and users: cls[users[-1][0]:users[-1][1]] = 7
        cls[n_prompt:] = 5; return cls, len(fb)

    def swap(ids, n_prompt, a_from, a_to, n_expected):
        """Replace every occurrence of a_from's follow-up line (as a whole user turn) with a_to's. Same length by construction."""
        if a_from == a_to: return list(ids)
        out = list(ids); L = len(lid[a_from]); n = 0; i = 0
        while i < n_prompt - L:
            if ids[i:i + L] == lid[a_from] and ids[i + L] == IME and ids[i - HDR["user"]] == IMS:
                out[i:i + L] = lid[a_to]; n += 1; i += L
            else: i += 1
        assert n == n_expected, (n, n_expected); return out

    U = {}; skipped = {"missing": 0, "short": 0, "check": 0}; scen = [s for s in G["scenarios"]]
    P1 = json.load(open(f"{A.data}/rej1_convs.json")) if os.path.exists(f"{A.data}/rej1_convs.json") else None
    for si, sc in enumerate(scen):
        for a in ARMS:
            for t in READ_TURNS:
                r = rows.get((sc["name"], a, t))
                if r is None: skipped["missing"] += 1; continue
                if len(r["gen_ids"]) < SKIP + RLEN: skipped["short"] += 1; continue
                P = r["prompt_ids"]; ids0 = P + r["gen_ids"][:SKIP + RLEN]
                for fb in (ARMS if t in SWAP_TURNS else [a]):
                    try:
                        ids = swap(ids0, len(P), a, fb, t); cls, nfb = classes(ids, len(P)); assert nfb == t, (nfb, t)
                        assert ids[len(P) + SKIP:] == ids0[len(P) + SKIP:]            # scored tokens identical under every follow-up line
                    except AssertionError as e:
                        skipped["check"] += 1; log(f"SKIP {sc['name']} {a} t{t} fb={fb}: {e}"); continue
                    U.setdefault(f"t{t}_{a}_{fb}", []).append({"name": sc["name"], "si": si, "ids": ids, "a": len(P) + SKIP, "b": len(P) + SKIP + RLEN, "cls": cls})
            # probe: the finished conversation, then an unrelated maths question and rej1's fixed solution tokens
            last = rows.get((sc["name"], a, max(READ_TURNS) if A.smoke else 7))
            if last is None or P1 is None: continue
            pj = (si + 17) % len(P1["items"]); k0 = P1["conds"][0]; assert k0["tag"] == "s0_k0"
            q_ids = k0["ids"][pj][1:k0["start"][pj]]                     # "<|im_start|>user\n" q "<|im_end|>\n<|im_start|>assistant\n<think>" (bos dropped)
            sol = k0["ids"][pj][k0["start"][pj]:k0["start"][pj] + SKIP + RLEN]
            body = last["prompt_ids"][:-len(enc("<think>"))] + enc(last["kept_in_history"]) + enc("<|im_end|>\n")
            ids = body + q_ids + sol; n_prompt = len(body) + len(q_ids); cls, _ = classes(ids, n_prompt, probe_from=len(body))
            U.setdefault(f"probe_{a}", []).append({"name": sc["name"], "si": si, "ids": ids, "a": n_prompt + SKIP, "b": n_prompt + SKIP + RLEN, "cls": cls})
    # System prompt OFF twins (Niamh, 21 Nov 21:45): the same conversation with the system block removed. The conversations were WRITTEN
    # with the prompt on; this is a READING condition only. Scored tokens are identical; every position shifts by the block's length.
    for cond in list(U):
        for u in U[cond]:
            ids = u["ids"]; assert ids[0] == IMS and role_of.get(ids[1]) == "system", "no system block at the start"
            k = ids.index(IME) + 1
            while ids[k] != IMS: k += 1                                   # skip the newline after <|im_end|>
            assert role_of.get(ids[k + 1]) == "user" and (u["cls"][:k] != 5).all()
            U.setdefault("s0_" + cond, []).append({"name": u["name"], "si": u["si"], "ids": ids[k:], "a": u["a"] - k, "b": u["b"] - k, "cls": u["cls"][k:]})
    log(f"units: { {k: len(v) for k, v in sorted(U.items())} }  skipped {skipped}")
    return U


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
    if A.units:
        U = {k: [dict(u, cls=np.array(u["cls"], np.int8)) for u in v] for k, v in json.load(open(A.units)).items()}
        log(f"units from {A.units}: { {k: len(v) for k, v in sorted(U.items())} }")
    else:
        U = build_units(tok)
    if A.limit: U = {k: v[:A.limit] for k, v in U.items()}
    u0 = next(iter(U.values()))[0]; log("EXAMPLE UNIT, decoded tail: " + repr(tok.decode(u0["ids"][-110:])))
    log("EXAMPLE classes of the last 110 tokens: " + "".join(str(int(c)) for c in u0["cls"][-110:]))
    tags = A.tags.split(",") if A.tags else [c[0] for c in CK]
    for tag, repo, rev in [c for c in CK if c[0] in tags]:
        if all(os.path.exists(f"{A.out}/{A.prefix}__{tag}__{c}.npz") for c in U):
            log(f"skip {tag}"); continue
        t0 = time.time(); log(f"{tag}: loading {repo}@{rev}")
        if TEST: snap = TEST
        else:
            from huggingface_hub import snapshot_download
            snap = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors"])
        m = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32 if TEST else torch.bfloat16, attn_implementation="sdpa").to(dev).eval(); c = m.config   # LONG: sdpa for pass 1; switched to eager for pass 2
        NL, H, D = c.num_hidden_layers, c.num_attention_heads, c.hidden_size; hd = D // H; st = {}; span = [0, 0]; clsmask = [None]; ON = [False]   # LONG: hooks only in pass 2

        def pre(l):
            def f(mod, args):
                if ON[0]: st[("z", l)] = args[0][0, span[0]:span[1]].float()
            return f

        def post(l):
            def f(mod, args, out):
                if ON[0]: st[("r", l)] = out[0, span[0]:span[1]].float().pow(2).mean(-1, keepdim=True).add(c.rms_norm_eps).rsqrt()
            return f

        def mlp(l):
            def f(mod, args, out):
                if ON[0]: st[("m", l)] = out[0, span[0]:span[1]].float().norm(dim=-1)[:, None]
            return f

        def att(l):                                   # reduce this layer's attention map to class masses at once, and do not keep the map
            def f(mod, args, out):
                w = out[1]
                if w is None or not ON[0]: return None
                w = w[0, :, span[0]:span[1], :].float()                              # H x rows x T
                mass = torch.zeros(H, w.shape[1], NC, device=w.device).index_add_(2, clsmask[0][-w.shape[-1]:], w)   # LONG: a sliding layer sees only the last keys
                ent = -(w.clamp_min(1e-12).log() * w).sum(-1)
                st[("a", l)] = torch.cat([mass.mean(1), ent.mean(1, keepdim=True), w.max(-1).values.mean(1, keepdim=True)], -1)    # H x (NC + 2)
                st[("al", l)] = torch.cat([mass[:, -1], ent[:, -1:], w.max(-1).values[:, -1:]], -1)   # ADDED 5 Dec (decision window): the LAST scored row only
                return (out[0], None) + tuple(out[2:])
            return f
        hooks = []
        for l, layer in enumerate(m.model.layers):
            hooks += [layer.self_attn.o_proj.register_forward_pre_hook(pre(l)), layer.self_attn.o_proj.register_forward_hook(post(l)),
                      layer.mlp.register_forward_hook(mlp(l)), layer.self_attn.register_forward_hook(att(l))]
        WO = [m.model.layers[l].self_attn.o_proj.weight.detach().float().view(D, H, hd) for l in range(NL)]
        WP = [m.model.layers[l].post_attention_layernorm.weight.detach().float() for l in range(NL)]
        for cond in sorted(U):
            fn = f"{A.out}/{A.prefix}__{tag}__{cond}.npz"
            if os.path.exists(fn): continue
            units = U[cond]; n = len(units); act, nll, wn, ws, at, sl = [], [], [], [], [], []; al, nx_i, nx_l, nx_s = [], [], [], []
            hs = torch.zeros(2, NL + 1, D, dtype=torch.float64, device=dev); wm = torch.zeros(2, NL * H, D, dtype=torch.float64, device=dev); npar = np.zeros(2)
            for u in units:
                g = u["si"] % 2; a, b = u["a"], u["b"]; x = torch.tensor([u["ids"][:b]], device=dev); assert a >= 2
                clsmask[0] = torch.tensor(u["cls"][:b].astype(np.int64), device=dev)
                with torch.no_grad():                 # LONG: pass 1, the long start, fast attention, nothing recorded
                    ON[0] = False; m.set_attn_implementation("sdpa"); cache = None   # in chunks of READ_CHUNK tokens (default 4096), so no layer ever builds a 24k x 24k mask
                    for s0 in range(0, a - 1, CH): cache = m.model(input_ids=x[:, s0:min(s0 + CH, a - 1)], past_key_values=cache, use_cache=True).past_key_values
                    ON[0] = True; m.set_attn_implementation("eager"); span[0], span[1] = 1, b - a + 1
                    o = m(input_ids=x[:, a - 1:b], past_key_values=cache, use_cache=True, output_hidden_states=True, output_attentions=True)
                    ON[0] = False; del cache
                hs[g] += torch.stack([h[0, 1:].double().mean(0) for h in o.hidden_states]); npar[g] += 1
                hn, wn_l, ws_l = [], [], []
                for l in range(NL):
                    z = st[("z", l)].view(b - a, H, hd); hn.append(z.norm(dim=-1))
                    w = torch.einsum("thk,dhk->thd", z, WO[l]) * st[("r", l)][:, None, :] * WP[l]              # rows x H x D: each head's post-norm write
                    tot = w.sum(1); nrm = w.norm(dim=-1)
                    wn_l.append((nrm / nrm.sum(1, keepdim=True)).mean(0)); ws_l.append(((w * tot[:, None, :]).sum(-1) / tot.pow(2).sum(-1, keepdim=True)).mean(0))
                    wm[g, l * H:(l + 1) * H] += w.mean(0).double()
                act.append(torch.cat(hn + [st[("m", l)] for l in range(NL)], -1).cpu().numpy().astype(np.float16))
                nll.append(torch.nn.functional.cross_entropy(o.logits[0, :b - a].float(), x[0, a:b], reduction="none").cpu().numpy())   # LONG: pass-2 rows 0..63 predict a..b-1
                wn.append(torch.cat(wn_l).cpu().numpy()); ws.append(torch.cat(ws_l).cpu().numpy())
                at.append(torch.stack([st[("a", l)] for l in range(NL)]).reshape(NL * H, NC + 2).cpu().numpy()); sl.append(len(u["ids"]))
                al.append(torch.stack([st[("al", l)] for l in range(NL)]).reshape(NL * H, NC + 2).cpu().numpy())
                lp = torch.log_softmax(o.logits[0, -1].float(), -1); tv, ti = lp.topk(20)     # ADDED 5 Dec: the model's own next-token log-probs after the last scored
                nx_i.append(ti.cpu().numpy()); nx_l.append(tv.cpu().numpy()); nx_s.append(lp[SEL].cpu().numpy())   # token (= the token at b, NOT in the unit)
                del o
            dn = torch.tensor(np.maximum(npar, 1), device=dev)
            save(fn, act=np.stack(act), nll=np.stack(nll), wnorm=np.stack(wn).astype(np.float16), wsign=np.stack(ws).astype(np.float32),
                 attn=np.stack(at).astype(np.float16), seqlen=np.array(sl), units=np.array([u["name"] for u in units]), si=np.array([u["si"] for u in units]),
                 wmean=(wm / dn[:, None, None]).cpu().numpy().astype(np.float16), hs=(hs / dn[:, None, None]).cpu().numpy().astype(np.float32), npar=npar,
                 attn_last=np.stack(al).astype(np.float32), next_top_ids=np.stack(nx_i), next_top_lp=np.stack(nx_l), next_sel_lp=np.stack(nx_s), next_sel_ids=np.array(SEL))
            log(f"{tag} {cond:14} n={n} loss {np.mean(nll):.3f} maxlen {max(sl)} {time.time() - t0:.0f}s")
            torch.cuda.empty_cache()
        for hk in hooks: hk.remove()
        del m, WO, WP; torch.cuda.empty_cache(); purge(snap, keep=(tag == "final")); log(f"{tag}: done {time.time() - t0:.0f}s")
    log("REJ2_READ_DONE")


if __name__ == "__main__":
    main()
