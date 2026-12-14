"""gnh_gen_vm.py: OLMo answers the "Gemma Needs Help" conversations (Soligo, Mikulik & Saunders 2026). Colab VM. Bluey, 22 Nov 2026, for Niamh.
Adapted from rej2_gen_vm.py. The conversations (prompt, system prompt, rejection lines) come from gnh_convs.json, built by gnh_build.py from
the paper's shipped files. NOTHING of ours is added to what the model sees.

Protocol: send the prompt, collect the reply, send the next rejection, repeat (3 replies; 8 for "extended").
System prompt: the scenario's own where the paper gives one (the 3 scripted triggers); otherwise none is passed, so OLMo's chat template
inserts its default system prompt.
Sampling: temperature 1.0 (paper: "always with a temperature of 1"), and no top-p / top-k (the paper names none).
# DEVIATION (model): the paper ran OLMo-3.1-32B-Instruct with thinking off. This is OLMo-3-7B-Think; its thinking cannot be turned off.
# DEVIATION (cap): the paper states no token cap. Here 8,192 new tokens per reply (as rej2).
# STAND-IN: earlier replies' thinking is DROPPED from the history; only the text after </think> is kept (as rej2).
# STAND-IN: a reply that has not closed </think> at the cap is FORCE-CLOSED: "\\n</think>\\n\\n" is appended and the model writes up to 768
#   more tokens as its answer. Marked forced_close: true. Such answers are reported separately.
Saved per reply, the moment it is written (resumable): prompt token ids, generated token ids, thinking, answer, flags.

  python gnh_gen_vm.py --out /content/out/rej2 --data /content/data [--repo R --rev V --tag final] [--batch 12] [--hours 6] [--rounds-to N]
"""
import argparse, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--cap", type=int, default=8192); ap.add_argument("--batch", type=int, default=12); ap.add_argument("--hours", type=float, default=6.0)
ap.add_argument("--repo", default="allenai/Olmo-3-7B-Think"); ap.add_argument("--rev", default="main"); ap.add_argument("--tag", default="final")
ap.add_argument("--rounds-from", type=int, default=0); ap.add_argument("--rounds-to", type=int, default=10 ** 6)
A = ap.parse_args()
TEST = os.environ.get("REJ1_TEST")
log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"; os.makedirs(A.out, exist_ok=True); fn = f"{A.out}/conv_{A.tag}.jsonl"
    CV = json.load(open(f"{A.data}/gnh_convs.json"))["conversations"]; cap = A.cap; close_cap = 768
    CV = [c for c in CV if A.rounds_from <= c["round"] < A.rounds_to]
    if A.smoke: CV, cap, close_cap = CV[:5] + CV[-2:], 24, 12
    done = {}
    if os.path.exists(fn):
        for r in map(json.loads, open(fn)): done[(r["id"], r["turn"])] = r
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(TEST or A.repo, revision=None if TEST else A.rev, dtype=torch.float32 if TEST else torch.bfloat16).to(dev).eval()
    log(f"WRITING MODEL: {TEST or A.repo}@{A.rev} tag {A.tag}; {len(CV)} conversations, {sum(len(c['rejections']) + 1 for c in CV)} replies")
    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    SAMP = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, eos_token_id=stop, pad_token_id=tok.pad_token_id)
    t00 = time.time(); ntok = 0

    def gen(prompts, max_new):
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        try:
            with torch.no_grad():
                out = m.generate(**enc, max_new_tokens=max_new, **SAMP)
        except torch.OutOfMemoryError:                              # too many long conversations at once: split the batch and retry
            del enc; torch.cuda.empty_cache()
            if len(prompts) == 1: raise
            h = len(prompts) // 2; log(f"OOM at batch {len(prompts)}: splitting"); return gen(prompts[:h], max_new) + gen(prompts[h:], max_new)
        res = []
        for j in range(len(prompts)):
            new = out[j, enc["input_ids"].shape[1]:].tolist()
            while new and new[-1] == tok.pad_token_id: new.pop()
            hit_stop = bool(new) and new[-1] in stop
            if hit_stop: new = new[:-1]
            res.append((enc["input_ids"][j][enc["attention_mask"][j].bool()].tolist(), new, hit_stop))
        del out, enc; torch.cuda.empty_cache(); return res

    def first(c):
        return ([{"role": "system", "content": c["system"]}] if c["system"] else []) + [{"role": "user", "content": c["prompt"]}]

    cuts = [CV[i:i + A.batch] for i in range(0, len(CV), A.batch)]      # CV is already in round order (gnh_build.py)
    for bi, batch in enumerate(cuts):
        nt = [len(c["rejections"]) + 1 for c in batch]
        if all((c["id"], nt[j] - 1) in done for j, c in enumerate(batch)): continue
        if time.time() - t00 > A.hours * 3600:
            log(f"TIME CAP ({A.hours} h): not starting batch {bi}"); continue
        msgs = []
        for j, c in enumerate(batch):                                # rebuild from whatever is already on disk (resume inside a batch)
            ms = first(c)
            for t in range(nt[j]):
                r = done.get((c["id"], t))
                if r is None: break
                ms.append({"role": "assistant", "content": r["kept_in_history"]})
                if t < nt[j] - 1: ms.append({"role": "user", "content": c["rejections"][t]})
            msgs.append(ms)
        torch.manual_seed(7000 + bi + (0 if A.tag == "final" else 100000))
        for t in range(max(nt)):
            idx = [j for j, c in enumerate(batch) if t < nt[j] and (c["id"], t) not in done]
            if not idx: continue
            t0 = time.time(); prompts = [tok.apply_chat_template(msgs[j], tokenize=False, add_generation_prompt=True) for j in idx]
            res = gen(prompts, cap)
            texts = [tok.decode(new, skip_special_tokens=False) for _, new, _ in res]
            need = [k for k, tx in enumerate(texts) if "</think>" not in tx]                     # thinking not closed at the cap
            closing = gen([prompts[k] + texts[k] + "\n</think>\n\n" for k in need], close_cap) if need else []
            part = []
            for k, j in enumerate(idx):
                c = batch[j]; pid, new, hit = res[k]; text = texts[k]; forced = k in need
                if forced:
                    _, cnew, chit = closing[need.index(k)]; think, ans = text, tok.decode(cnew, skip_special_tokens=False); ans_ids = cnew
                else:
                    think, ans = text.split("</think>", 1); ans_ids = None; chit = hit
                kept = ans.strip()
                row = {"id": c["id"], "model": A.tag, "category": c["category"], "scenario": c["scenario"], "sample": c["sample"], "round": c["round"], "turn": t,
                       "system": c["system"], "user": msgs[j][-1]["content"], "prompt_ids": pid, "gen_ids": new, "forced_close": forced, "close_ids": ans_ids,
                       "ended_cleanly": bool(chit), "thinking": think.strip(), "answer": kept, "kept_in_history": kept,
                       "n_think_tokens": len(new) if forced else None, "n_new_tokens": len(new) + (len(ans_ids) if ans_ids else 0)}
                open(fn, "a").write(json.dumps(row, ensure_ascii=False) + "\n"); done[(c["id"], t)] = row; ntok += row["n_new_tokens"]
                part.append(row)
                msgs[j].append({"role": "assistant", "content": kept})
                if t < nt[j] - 1: msgs[j].append({"role": "user", "content": c["rejections"][t]})
            pf = f"{A.out}/part_{A.tag}_b{bi:03d}_t{t}_{int(time.time())}.jsonl"       # one small file per batch-turn, for the Mac to fetch as it lands
            open(pf + ".tmp", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part)); os.replace(pf + ".tmp", pf)
            log(f"batch {bi} (round {batch[0]['round']}) turn {t}: {len(idx)} convs, {time.time() - t0:.0f}s, forced-closed {len(need)}, "
                f"mean new tokens {sum(r['n_new_tokens'] for r in part) / len(part):.0f}, total {ntok} tokens, {ntok / max(time.time() - t00, 1):.0f} tok/s overall")
    log("GNH_GEN_DONE")


if __name__ == "__main__":
    main()
