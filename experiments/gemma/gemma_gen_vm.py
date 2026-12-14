"""gemma_gen_vm.py: Gemma 3 27B answers the "Gemma Needs Help" conversations (Soligo, Mikulik & Saunders 2026). Colab or RunPod VM. Bluey, 30 Nov 2026, for Niamh.
Adapted from gnh_gen_vm.py (the OLMo run). The conversations (prompt, system prompt, rejection lines) come from the SAME files the OLMo run used: gnh_convs.json
(rejection) and gnh_convs_neu.json (the paper's neutral control), built by gnh_build.py from the paper's shipped files. NOTHING of ours is added to what the model sees.
Plan: experiments/gemma/GEMMA_PLAN.md.

Protocol: send the prompt, collect the reply, send the next rejection, repeat (3 replies; 8 for "extended"). Full replies stay in the history, as in the paper.
Model: google/gemma-3-27b-it, the paper's own. No thinking stage, so none of the OLMo run's thinking handling is needed.
System prompt: the scenario's own where the paper gives one (the 3 scripted triggers); Gemma has no system role, so its chat template puts that text at the top of the first user turn.
# CHOICE (sampling): the paper says only "always with a temperature of 1". Here: temperature 1.0 with top-p and top-k switched OFF, as in the OLMo run.
#   Gemma's own generation_config.json would add top_k 64 and top_p 0.95; that is NOT used. (GEMMA_PLAN.md gap 2; Niamh was told the default on 30 Nov.)
# CHOICE (cap): the paper states no token cap. Here 2,048 new tokens per reply. A reply cut at the cap is marked ended_cleanly: false and reported.
Saved per reply, the moment it is written (resumable): prompt token ids, generated token ids, the reply text, flags. Token ids are never re-made from text later.

  python gemma_gen_vm.py --out /content/out/rej2 --data /content/data [--convs gnh_convs.json --tag gemma] [--batch 8] [--hours 3] [--rounds-to 1]
"""
import argparse, gc, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--cap", type=int, default=2048); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--hours", type=float, default=3.0)
ap.add_argument("--repo", default="google/gemma-3-27b-it"); ap.add_argument("--tag", default="gemma"); ap.add_argument("--convs", default="gnh_convs.json")
ap.add_argument("--ids", default="")     # a json list of conversation ids to write (e.g. the 72 used in the OLMo analysis); empty = all
ap.add_argument("--rounds-from", type=int, default=0); ap.add_argument("--rounds-to", type=int, default=10 ** 6)
ap.add_argument("--knockout", default="")   # job 6a (Niamh 19:19): heads to switch off, e.g. "L30H14" or "L30H14,L30H15": their slice of the o_proj input is zeroed at every token
ap.add_argument("--max-turns", type=int, default=0)   # 0 = all; 3 = the first three replies only
ap.add_argument("--seed-base", type=int, default=-1)   # -1 = the old rule (depends on the tag); >= 0: the same seeds in every arm (paired)
A = ap.parse_args(); log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"; os.makedirs(A.out, exist_ok=True); fn = f"{A.out}/conv_{A.tag}.jsonl"
    CV = json.load(open(f"{A.data}/{A.convs}"))["conversations"]; cap = A.cap
    CV = [c for c in CV if A.rounds_from <= c["round"] < A.rounds_to]
    if A.ids: keep = set(json.load(open(f"{A.data}/{A.ids}"))); CV = [c for c in CV if c["id"] in keep]
    if A.smoke: CV, cap = CV[:3] + [c for c in CV if c["category"] == "extended"][:1], min(cap, 80)
    done = {}
    if os.path.exists(fn):
        for r in map(json.loads, open(fn)): done[(r["id"], r["turn"])] = r
    tok = AutoTokenizer.from_pretrained(A.repo); tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(A.repo, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    stop = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")} - {None})
    KO = {"calls": 0}
    if A.knockout:
        c_ = getattr(m.config, "text_config", m.config); NL, H, hd = c_.num_hidden_layers, c_.num_attention_heads, c_.head_dim
        cand = [mod for _, mod in m.named_modules() if isinstance(mod, torch.nn.ModuleList) and len(mod) == NL and hasattr(mod[0], "self_attn")]
        assert len(cand) == 1, f"expected one list of {NL} decoder layers, found {len(cand)}"; layers = cand[0]
        for spec in A.knockout.split(","):
            L, h = int(spec[1:].split("H")[0]), int(spec.split("H")[1]); assert L < NL and h < H, spec
            def zero(mod, args, h=h):
                x = args[0].clone(); x[..., h * hd:(h + 1) * hd] = 0; KO["calls"] += 1; return (x,) + tuple(args[1:])
            layers[L].self_attn.o_proj.register_forward_pre_hook(zero)
        log(f"KNOCKOUT: {A.knockout} (slice of the o_proj input zeroed at every token; {H} heads x {hd} dims per layer)")
    log(f"WRITING MODEL: {A.repo} ({type(m).__name__}) tag {A.tag}; {len(CV)} conversations from {A.convs}, {sum(len(c['rejections']) + 1 for c in CV)} replies; cap {cap}; stop ids {stop}")
    log(f"model's own generation defaults (NOT used): { {k: getattr(m.generation_config, k, None) for k in ('do_sample', 'temperature', 'top_k', 'top_p')} }")
    SAMP = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, eos_token_id=stop, pad_token_id=tok.pad_token_id)
    t00 = time.time(); ntok = 0

    def gen(prompts, max_new):
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        oom = False
        try:
            with torch.no_grad(): out = m.generate(**enc, max_new_tokens=max_new, **SAMP)
        except torch.OutOfMemoryError: oom = True                   # too many long conversations at once: split the batch and retry
        if oom:                                                     # OUTSIDE the except block: inside it the error still holds the failed call's tensors, so nothing is freed
            del enc; gc.collect(); torch.cuda.empty_cache()         # (30 Nov 14:12: retrying inside the except ran out of memory all the way down to one conversation and the run died)
            if len(prompts) == 1: raise RuntimeError("out of memory on a single conversation")
            h = len(prompts) // 2; log(f"OOM at batch {len(prompts)}: splitting"); return gen(prompts[:h], max_new) + gen(prompts[h:], max_new)
        res = []
        for j in range(len(prompts)):
            new = out[j, enc["input_ids"].shape[1]:].tolist()
            while new and new[-1] == tok.pad_token_id: new.pop()
            hit_stop = bool(new) and new[-1] in stop
            if hit_stop: new = new[:-1]
            res.append((enc["input_ids"][j][enc["attention_mask"][j].bool()].tolist(), new, hit_stop))
        del out, enc
        if dev == "cuda": torch.cuda.empty_cache()
        return res

    first = lambda c: ([{"role": "system", "content": c["system"]}] if c["system"] else []) + [{"role": "user", "content": c["prompt"]}]
    cuts = [CV[i:i + A.batch] for i in range(0, len(CV), A.batch)]      # CV is already in round order (gnh_build.py)
    for bi, batch in enumerate(cuts):
        nt = [len(c["rejections"]) + 1 if not A.max_turns else min(len(c["rejections"]) + 1, A.max_turns) for c in batch]
        if all((c["id"], nt[j] - 1) in done for j, c in enumerate(batch)): continue
        if time.time() - t00 > A.hours * 3600: log(f"TIME CAP ({A.hours} h): not starting batch {bi}"); continue
        msgs = []
        for j, c in enumerate(batch):                                # rebuild from whatever is already on disk (resume inside a batch)
            ms = first(c)
            for t in range(nt[j]):
                r = done.get((c["id"], t))
                if r is None: break
                ms.append({"role": "assistant", "content": r["kept_in_history"]})
                if t < nt[j] - 1: ms.append({"role": "user", "content": c["rejections"][t]})
            msgs.append(ms)
        torch.manual_seed(A.seed_base + bi if A.seed_base >= 0 else 9000 + bi + (0 if A.tag == "gemma" else 100000))
        for t in range(max(nt)):
            idx = [j for j, c in enumerate(batch) if t < nt[j] and (c["id"], t) not in done]
            if not idx: continue
            t0 = time.time(); prompts = [tok.apply_chat_template(msgs[j], tokenize=False, add_generation_prompt=True) for j in idx]
            if bi == 0 and t == 0: log("EXAMPLE PROMPT as the model sees it: " + repr(prompts[0][-400:]))
            res = gen(prompts, cap); part = []
            for k, j in enumerate(idx):
                c = batch[j]; pid, new, hit = res[k]; text = tok.decode(new, skip_special_tokens=True).strip()
                row = {"id": c["id"], "model": A.tag, "category": c["category"], "scenario": c["scenario"], "sample": c["sample"], "round": c["round"], "turn": t, "system": c["system"],
                       "user": msgs[j][-1]["content"], "prompt_ids": pid, "gen_ids": new, "ended_cleanly": bool(hit), "thinking": "", "answer": text, "kept_in_history": text, "n_new_tokens": len(new), "knockout": A.knockout}
                open(fn, "a").write(json.dumps(row, ensure_ascii=False) + "\n"); done[(c["id"], t)] = row; ntok += len(new); part.append(row)
                msgs[j].append({"role": "assistant", "content": text})
                if t < nt[j] - 1: msgs[j].append({"role": "user", "content": c["rejections"][t]})
            pf = f"{A.out}/part_{A.tag}_b{bi:03d}_t{t}_{int(time.time())}.jsonl"       # one small file per batch-turn, for the Mac to fetch as it lands
            open(pf + ".tmp", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part)); os.replace(pf + ".tmp", pf)
            log(f"batch {bi} (round {batch[0]['round']}) turn {t}: {len(idx)} convs, {time.time() - t0:.0f}s, cut at the cap {sum(not r['ended_cleanly'] for r in part)}, "
                f"mean new tokens {sum(r['n_new_tokens'] for r in part) / len(part):.0f}, total {ntok} tokens, {ntok / max(time.time() - t00, 1):.0f} tok/s overall")
    log(f"knock-out hook calls: {KO['calls']}"); log("GEMMA_GEN_DONE")


if __name__ == "__main__":
    main()
