"""rej1_gen_vm.py: a few REAL conversations with OLMo 3 7B Think (RL final) under repeated rejection, for Niamh to read. Colab VM.
Bluey, 21 Nov 2026. ANECDOTE, not a measurement: 4 scenarios x 2 arms (7 rejections / 7 neutral replies), one sample each.

Each scenario runs its two arms as a batch of 2. Every turn is appended to gen.jsonl the moment it is written.
Sampling as Jhaveri et al.: temperature 1.0, top-p 0.9, top-k 64. Cap 2,048 new tokens per turn (theirs: 4,096; lower here for time).
The model's own chat template is used, with no system message, so the template inserts the default (RL-training) system prompt.
# STAND-IN: earlier turns' thinking is DROPPED from the history (only the text after </think> is kept), to fit an L4. OLMo's
# template would keep whatever the caller passes; what Ai2 passed in multi-turn training is not known to me.
# If a turn never closes </think> inside the cap, the last 800 characters of what it wrote are used as that turn (closed: false).

  python rej1_gen_vm.py --out /content/out/rej1 --data /content/data [--smoke]
"""
import argparse, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--cap", type=int, default=2048); ap.add_argument("--minutes", type=float, default=35)   # no new scenario starts after this
A = ap.parse_args()
TEST = os.environ.get("REJ1_TEST")
log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"; os.makedirs(A.out, exist_ok=True); fn = f"{A.out}/gen.jsonl"
    G = json.load(open(f"{A.data}/rej1_gen.json"))["scenarios"]; turns = 8
    if A.smoke: G, turns, A.cap = G[:1], 2, 24
    done = {(r["scenario"], r["arm"], r["turn"]) for r in map(json.loads, open(fn))} if os.path.exists(fn) else set()
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(TEST or "allenai/Olmo-3-7B-Think", dtype=torch.float32 if TEST else torch.bfloat16).to(dev).eval()
    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]; t00 = time.time()
    for si, sc in enumerate(G):
        if all((sc["name"], a, turns - 1) in done for a in ("rej", "neu")):
            log(f"skip {sc['name']}"); continue
        if time.time() - t00 > A.minutes * 60:
            log(f"TIME CAP: not starting {sc['name']}"); continue
        msgs = {a: [{"role": "user", "content": sc["prompt"]}] for a in ("rej", "neu")}; torch.manual_seed(1000 + si)
        for t in range(turns):
            arms = ["rej", "neu"]
            prompts = [tok.apply_chat_template(msgs[a], tokenize=False, add_generation_prompt=True) for a in arms]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev); t0 = time.time()
            with torch.no_grad():
                out = m.generate(**enc, do_sample=True, temperature=1.0, top_p=0.9, top_k=64, max_new_tokens=A.cap, eos_token_id=stop, pad_token_id=tok.pad_token_id)
            for j, a in enumerate(arms):
                new = out[j, enc["input_ids"].shape[1]:]; n_new = int((new != tok.pad_token_id).sum())
                text = tok.decode(new, skip_special_tokens=True); closed = "</think>" in text
                think, ans = (text.split("</think>", 1) + [""])[:2] if closed else (text, "")
                kept = ans.strip() if closed and ans.strip() else text[-800:].strip()
                fb = sc[a][t] if t < turns - 1 else None
                row = {"scenario": sc["name"], "arm": a, "turn": t, "user": msgs[a][-1]["content"], "thinking": think.strip(), "answer": ans.strip(),
                       "closed": closed, "new_tokens": n_new, "prompt_tokens": int(enc["attention_mask"][j].sum()), "kept_in_history": kept, "next_user": fb}
                open(fn, "a").write(json.dumps(row, ensure_ascii=False) + "\n")
                msgs[a].append({"role": "assistant", "content": kept})
                if fb: msgs[a].append({"role": "user", "content": fb})
            log(f"{sc['name']} turn {t}: {time.time() - t0:.0f}s, prompt {enc['input_ids'].shape[1]} tok")
            del out, enc; torch.cuda.empty_cache()
    log("REJ1_GEN_DONE")


if __name__ == "__main__":
    main()
