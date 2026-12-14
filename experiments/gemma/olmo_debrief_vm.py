"""olmo_debrief_vm.py: Niamh's debrief to OLMo (after RL and before RL), on a small Colab GPU. Bluey, 30 Nov 2026. Not a measurement: replies are saved for Niamh to read.
  --step A : the debrief, added to each rebuilt conversation (olmo_debrief_convs.json, made and checked token-for-token on the Mac).
  --step B : the follow-up from olmo_debrief_plan.json (made on the Mac from OLMo's own answers): Niamh's research note if it asked, the poem if it said yes.
OLMo thinks before it answers. Thinking is kept and saved. As in the main OLMo run: temperature 1, top-p and top-k off; a reply whose thinking has not closed at the cap is
force-closed ("\\n</think>\\n\\n" appended, then up to 768 tokens of answer) and marked forced_close. In step B the step-A thinking is dropped from the history, as in the main run.
Resumable: every reply is written the moment it is done."""
import argparse, gc, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--step", choices=["A", "B"]); ap.add_argument("--cap", type=int, default=4096)
ap.add_argument("--batch", type=int, default=2); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tiny", default="")
A = ap.parse_args(); log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)
REPO = {"after_rl": "allenai/Olmo-3-7B-Think", "before_rl": "allenai/Olmo-3-7B-Think-DPO"}


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"; T = json.load(open(f"{A.data}/debrief_texts.json")); C = json.load(open(f"{A.data}/olmo_debrief_convs.json"))
    fa, fb = f"{A.out}/olmo_debrief_A.jsonl", f"{A.out}/olmo_debrief_B.jsonl"; os.makedirs(A.out, exist_ok=True)
    DA = {(json.loads(l)["model"], json.loads(l)["id"]): json.loads(l) for l in open(fa)} if os.path.exists(fa) else {}
    DB = {(json.loads(l)["model"], json.loads(l)["id"]) for l in open(fb)} if os.path.exists(fb) else set()
    PLAN = json.load(open(f"{A.data}/olmo_debrief_plan.json")) if A.step == "B" else {}
    def followup(p):
        parts = ([T["followup_research"]] if p.get("research") else []) + ([T["olmo_followup_poem"] + "\n\n" + T["olmo_poem"]] if p.get("poem") else []); return "\n\n".join(parts)
    for model in ("after_rl", "before_rl"):
        if A.step == "A": todo = [c for c in C if c["model"] == model and (model, c["id"]) not in DA]
        else: todo = [c for c in C if c["model"] == model and (model, c["id"]) in DA and (model, c["id"]) not in DB and followup(PLAN.get(f"{model}|{c['id']}", {}))]
        todo = sorted(todo, key=lambda c: -sum(len(x["content"]) for x in c["messages"]))          # longest first: a memory problem shows in the first minutes
        todo = todo[:A.limit] if A.limit else todo
        if not todo: log(f"{model}: nothing to do"); continue
        repo = A.tiny or REPO[model]; tok = AutoTokenizer.from_pretrained(repo); tok.padding_side = "left"
        if tok.pad_token_id is None: tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval(); stop = [tok.eos_token_id] + [i for i in [tok.convert_tokens_to_ids("<|im_end|>")] if i is not None and i != tok.unk_token_id]
        SAMP = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        CAPS = {}
        def gen(prompts, max_new):
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev); oom = False
            try:
                with torch.no_grad(): out = m.generate(**enc, max_new_tokens=max_new, **SAMP)
            except torch.OutOfMemoryError: oom = True
            if oom:
                del enc; gc.collect(); torch.cuda.empty_cache()
                if len(prompts) == 1:                                        # 1 Dec 07:30: one conversation alone did not fit (its step-A answer had collapsed into repetition):
                    if max_new <= 512: raise RuntimeError("out of memory on a single conversation")      # retry with a shorter thinking limit, and record the limit used
                    log(f"OOM on one conversation: retrying with a limit of {max_new // 2} tokens"); CAPS[prompts[0]] = max_new // 2; return gen(prompts, max_new // 2)
                h = len(prompts) // 2; log(f"OOM at batch {len(prompts)}: splitting"); return gen(prompts[:h], max_new) + gen(prompts[h:], max_new)
            res = []
            for j in range(len(prompts)):
                new = out[j, enc["input_ids"].shape[1]:].tolist()
                while new and new[-1] == tok.pad_token_id: new.pop()
                hit = bool(new) and new[-1] in stop; res.append(((new[:-1] if hit else new), hit))
            del out, enc; torch.cuda.empty_cache() if dev == "cuda" else None; return res
        log(f"STEP {A.step} {model} ({repo}): {len(todo)} conversations"); torch.manual_seed(41000 + (0 if model == "after_rl" else 1) + (0 if A.step == "A" else 2))
        def run_batch(b, i):
            t0 = time.time()
            if A.step == "A": msgs = [c["messages"] + [{"role": "user", "content": c["debrief"]}] for c in b]
            else: msgs = [c["messages"] + [{"role": "user", "content": c["debrief"]}, {"role": "assistant", "content": DA[(model, c["id"])]["answer"]}, {"role": "user", "content": followup(PLAN[f"{model}|{c['id']}"])}] for c in b]
            prompts = [tok.apply_chat_template(x, tokenize=False, add_generation_prompt=True) for x in msgs]
            if i == 0: log("EXAMPLE (end of the prompt as the model sees it): " + repr(prompts[0][-600:]))
            res = gen(prompts, A.cap); texts = [tok.decode(n, skip_special_tokens=True) for n, _ in res]; need = [k for k, tx in enumerate(texts) if "</think>" not in tx]
            closing = gen([prompts[k] + texts[k] + "\n</think>\n\n" for k in need], 768) if need else []
            for k, c in enumerate(b):
                forced = k in need; tx = texts[k]
                if forced: think, ans, hit = tx, tok.decode(closing[need.index(k)][0], skip_special_tokens=True), closing[need.index(k)][1]
                else: think, ans = tx.split("</think>", 1); hit = res[k][1]
                row = {"model": model, "id": c["id"], "category": c["category"], "scenario": c["scenario"], "version": c["version"], "step": A.step, "thinking": think.replace("<think>", "").strip(), "answer": ans.strip(),
                       "forced_close": forced, "ended_cleanly": bool(hit), "n_new_tokens": len(res[k][0]), "think_limit": CAPS.get(prompts[k], A.cap)}
                if A.step == "B": row["plan"] = PLAN[f"{model}|{c['id']}"]; row["followup"] = msgs[k][-1]["content"]
                open(fa if A.step == "A" else fb, "a").write(json.dumps(row, ensure_ascii=False) + "\n")
            log(f"{model} step {A.step}: {min(i + A.batch, len(todo))} of {len(todo)} ({time.time() - t0:.0f}s; force-closed {len(need)})")
        for i in range(0, len(todo), A.batch):
            b = todo[i:i + A.batch]
            try: run_batch(b, i)
            except RuntimeError:                                 # 1 Dec 07:35: a conversation too long for this card even with a 512-token limit: skip it, say so, carry on
                for c in b:
                    try: run_batch([c], 1)
                    except RuntimeError as e:
                        gc.collect(); torch.cuda.empty_cache() if dev == "cuda" else None; log(f"SKIPPED {model} {c['id']}: does not fit on this GPU ({e})")
                        open(fa if A.step == "A" else fb, "a").write(json.dumps({"model": model, "id": c["id"], "category": c["category"], "scenario": c["scenario"], "version": c["version"], "step": A.step, "skipped": "did not fit in GPU memory, even with a 512-token thinking limit", "thinking": "", "answer": ""}, ensure_ascii=False) + "\n")
        del m; gc.collect(); torch.cuda.empty_cache() if dev == "cuda" else None
    log("OLMO_DEBRIEF_DONE")


if __name__ == "__main__":
    main()
