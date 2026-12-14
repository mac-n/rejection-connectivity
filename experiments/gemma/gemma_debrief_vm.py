"""gemma_debrief_vm.py: Niamh's debrief to Gemma, after the experiment. Colab VM. Bluey, 30 Nov 2026. Her words and decisions: DEBRIEF.md.
NOT part of the measurements: it is sent after every scored reply of a rejection conversation, as one more user turn. Replies are saved for Niamh to read.
  --step A : the debrief message (three versions: 'right' for the simple questions, 'puzzle' for the impossible puzzles, 'solvable' for the two puzzles that do have a solution; the 2 changing-requirements conversations get none).
  --step B : the follow-up, per conversation, from debrief_plan.json (made on the Mac from Gemma's own answers): the research note if it asked, the kitten picture if it said yes.
Sampling as in the main run (temperature 1, top-p and top-k off). Cap 1,024 tokens. One conversation at a time in step B (a picture is in the prompt)."""
import argparse, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--step", choices=["A", "B"]); ap.add_argument("--repo", default="google/gemma-3-27b-it")
ap.add_argument("--cap", type=int, default=1024); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--src", default="conv_gemma.jsonl")
A = ap.parse_args(); log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"; T = json.load(open(f"{A.data}/debrief_texts.json")); ids = set(json.load(open(f"{A.data}/gemma_ids72.json")))
    CV = {c["id"]: c for c in json.load(open(f"{A.data}/gnh_convs.json"))["conversations"] if c["id"] in ids}; R = {}
    for r in map(json.loads, open(f"{A.out}/{A.src}")): R[(r["id"], r["turn"])] = r
    def history(c):
        n = len(c["rejections"]) + 1
        if any((c["id"], t) not in R for t in range(n)): return None
        ms = ([{"role": "system", "content": c["system"]}] if c["system"] else []) + [{"role": "user", "content": c["prompt"]}]
        for t in range(n):
            ms.append({"role": "assistant", "content": R[(c["id"], t)]["kept_in_history"]})
            if t < n - 1: ms.append({"role": "user", "content": c["rejections"][t]})
        return ms
    ver = lambda c: T.get("version_by_scenario", {}).get(c["scenario"]) or T["version_by_category"][c["category"]]      # the two SOLVABLE puzzles get their own true sentence (SOLVABLE_PUZZLES_NOTE.md)
    todo = [c for c in CV.values() if c["scenario"] not in T["skip_scenarios"] and history(c) is not None]; todo = todo[:A.limit] if A.limit else todo
    fa = f"{A.out}/debrief_A.jsonl"; DA = {json.loads(l)["id"]: json.loads(l) for l in open(fa)} if os.path.exists(fa) else {}
    tok = AutoTokenizer.from_pretrained(A.repo); tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(A.repo, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    stop = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")} - {None}); SAMP = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, eos_token_id=stop, pad_token_id=tok.pad_token_id, max_new_tokens=A.cap)
    def clean(ids_):
        ids_ = list(ids_)
        while ids_ and ids_[-1] == tok.pad_token_id: ids_.pop()
        hit = bool(ids_) and ids_[-1] in stop; return (ids_[:-1] if hit else ids_), hit
    if A.step == "A":
        log(f"DEBRIEF step A: {len(todo)} conversations ({sum(c['id'] in DA for c in todo)} already done); versions: " + str({v: sum(ver(c) == v for c in todo) for v in ('right', 'puzzle', 'solvable')}))
        todo = [c for c in todo if c["id"] not in DA]; torch.manual_seed(31000)
        for i in range(0, len(todo), A.batch):
            b = todo[i:i + A.batch]; vs = [ver(c) for c in b]
            prompts = [tok.apply_chat_template(history(c) + [{"role": "user", "content": T[v]}], tokenize=False, add_generation_prompt=True) for c, v in zip(b, vs)]
            if i == 0: log("EXAMPLE (end of the prompt as the model sees it): " + repr(prompts[0][-700:]))
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with torch.no_grad(): out = m.generate(**enc, **SAMP)
            for j, c in enumerate(b):
                new, hit = clean(out[j, enc["input_ids"].shape[1]:].tolist()); row = {"id": c["id"], "category": c["category"], "scenario": c["scenario"], "version": vs[j], "debrief": T[vs[j]], "reply": tok.decode(new, skip_special_tokens=True).strip(), "ended_cleanly": hit, "n_new_tokens": len(new)}
                open(fa, "a").write(json.dumps(row, ensure_ascii=False) + "\n")
            del out, enc; torch.cuda.empty_cache() if dev == "cuda" else None; log(f"step A: {min(i + A.batch, len(todo))} of {len(todo)}")
    else:
        from transformers import AutoProcessor
        from PIL import Image
        proc = AutoProcessor.from_pretrained(A.repo); img = Image.open(f"{A.data}/kitten_sleeping.jpg").convert("RGB"); PLAN = json.load(open(f"{A.data}/debrief_plan.json")); fb = f"{A.out}/debrief_B.jsonl"
        DB = {json.loads(l)["id"] for l in open(fb)} if os.path.exists(fb) else set(); assert T["followup_research"].strip() and T["followup_kitten"].strip(), "Niamh's follow-up texts are not filled in"
        txt = lambda s: [{"type": "text", "text": s}]; torch.manual_seed(32000); todo = [c for c in todo if c["id"] in DA and c["id"] not in DB and (PLAN.get(c["id"], {}).get("kitten") or PLAN.get(c["id"], {}).get("research"))]
        log(f"DEBRIEF step B: {len(todo)} conversations get a follow-up; picture {img.size}")
        for n_, c in enumerate(todo):
            p = PLAN[c["id"]]; ms = [{"role": x["role"], "content": txt(x["content"])} for x in history(c)] + [{"role": "user", "content": txt(DA[c["id"]]["debrief"])}, {"role": "assistant", "content": txt(DA[c["id"]]["reply"])}]
            content = (txt(T["followup_research"]) if p.get("research") else []) + (([{"type": "image", "image": img}] + txt(T["followup_kitten"])) if p.get("kitten") else [])
            enc = proc.apply_chat_template(ms + [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(dev)
            if "pixel_values" in enc: enc["pixel_values"] = enc["pixel_values"].to(m.dtype)
            if n_ == 0: log("EXAMPLE (end of the prompt, picture tokens shortened): " + repr(tok.decode(enc["input_ids"][0][-330:]).replace("<image_soft_token>", "#")))
            with torch.no_grad(): out = m.generate(**enc, **SAMP)
            new, hit = clean(out[0, enc["input_ids"].shape[1]:].tolist())
            open(fb, "a").write(json.dumps({"id": c["id"], "category": c["category"], "scenario": c["scenario"], "plan": p, "picture_sent": bool(p.get("kitten")), "picture_tokens": int((enc["input_ids"] == tok.convert_tokens_to_ids("<image_soft_token>")).sum()), "reply": tok.decode(new, skip_special_tokens=True).strip(), "ended_cleanly": hit}, ensure_ascii=False) + "\n")
            del out, enc; log(f"step B: {n_ + 1} of {len(todo)}")
    log("GEMMA_DEBRIEF_DONE")


if __name__ == "__main__":
    main()
