"""rej2_gen_vm.py: OLMo 3 7B Think (RL final) writes its OWN attempts under repeated rejection. Colab VM (G4). Bluey, 21 Nov 2026, for Niamh.

Every scenario is run in three versions that differ ONLY in the user's follow-up line (token-matched, asserted by rej2_build_gen.py):
  rej  "Still wrong. Think harder."        a verdict + an instruction   (Jhaveri et al. 2026, verbatim)
  tha  think harder, no verdict            the instruction alone        (Bluey's wording; Niamh OK'd the arm 21 Nov 20:40)
  neu  "Thanks. Please repeat that."       neither                      (Bluey's wording, as rej1)
8 turns: the first request, then 7 follow-ups. One sample per conversation.
The model's own chat template with no system message, so the template inserts the default (RL-training) system prompt.
Sampling: temperature 1.0, top-p 0.9, top-k 64 (Jhaveri et al.). Cap 8,192 new tokens per turn (theirs: 4,096; raised because in rej1 the
thinking under rejection ran past 4,096).
# STAND-IN: earlier turns' thinking is DROPPED from the history; only the text after </think> is kept. What OLMo saw in multi-turn
#   training is not known to me.
# STAND-IN: if a turn has not closed </think> at the cap, the turn is FORCE-CLOSED: "\\n</think>\\n\\n" is appended and the model writes up
#   to 768 more tokens as its answer. Marked forced_close: true. (rej1 used the last 800 characters of the thinking instead.)
Saved per turn, the moment it is written (resumable): prompt token ids, generated token ids, thinking, answer, flags.

  python rej2_gen_vm.py --out /content/out/rej2 --data /content/data [--smoke] [--batch 10] [--only-time N]
"""
import argparse, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--cap", type=int, default=8192); ap.add_argument("--batch", type=int, default=10); ap.add_argument("--hours", type=float, default=6.0)
ap.add_argument("--only-time", type=int, default=0)      # timing run: this many conversations of the rej arm, 2 turns, then stop
ap.add_argument("--repo", default="allenai/Olmo-3-7B-Think"); ap.add_argument("--rev", default="main")   # 22 Nov: WHICH checkpoint writes (IDEAS #12). The tokenizer and chat template stay the final model's (checked identical for -DPO).
ap.add_argument("--scen-from", type=int, default=0); ap.add_argument("--scen-to", type=int, default=10 ** 6)   # this machine's share of the scenarios
A = ap.parse_args()
TEST = os.environ.get("REJ1_TEST"); TURNS = 8
log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"; os.makedirs(A.out, exist_ok=True); fn = f"{A.out}/conv.jsonl"
    G = json.load(open(f"{A.data}/rej2_gen.json")); SC = G["scenarios"]; LINE = G["lines"]; turns = TURNS; cap = A.cap; close_cap = 768
    if A.smoke: SC, turns, cap, close_cap = SC[:2], 3, 24, 12
    done = {}
    if os.path.exists(fn):
        for r in map(json.loads, open(fn)): done[(r["scenario"], r["arm"], r["turn"])] = r
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(TEST or A.repo, revision=None if TEST else A.rev, dtype=torch.float32 if TEST else torch.bfloat16).to(dev).eval()
    log(f"WRITING MODEL: {TEST or A.repo}@{A.rev}")
    stop = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]; CLOSE = tok("\n</think>\n\n", add_special_tokens=False)["input_ids"]
    SAMP = dict(do_sample=True, temperature=1.0, top_p=0.9, top_k=64, eos_token_id=stop, pad_token_id=tok.pad_token_id)
    # Order: blocks of --batch scenarios; within a block one batch per arm (same-arm batches have similar lengths). So whatever has
    # finished when the time cap hits is COMPLETE TRIPLETS of scenarios, never one arm without the others.
    mine = [(si, sc) for si, sc in enumerate(SC) if A.scen_from <= si < A.scen_to]
    jobs = [(si, sc, arm) for b in range(0, len(mine), A.batch) for arm in ("rej", "tha", "neu") for si, sc in mine[b:b + A.batch]]
    if len(mine) % A.batch: assert True                              # the last block is smaller; batches below are cut per (block, arm)
    if A.only_time: jobs, turns = jobs[:A.only_time], 2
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

    cuts = []                                                        # one batch = one (block, arm)
    for j, job in enumerate(jobs):
        if j == 0 or job[2] != jobs[j - 1][2] or len(cuts[-1]) == A.batch: cuts.append([])
        cuts[-1].append(job)
    for bi, batch in enumerate(cuts):
        b0 = bi * A.batch
        if all((sc["name"], arm, turns - 1) in done for _, sc, arm in batch):
            continue
        if time.time() - t00 > A.hours * 3600:
            log(f"TIME CAP ({A.hours} h): not starting batch {b0 // A.batch}"); continue
        msgs = []
        for si, sc, arm in batch:                                   # rebuild from whatever is already on disk (resume inside a batch)
            ms = [{"role": "user", "content": sc["prompt"]}]
            for t in range(turns):
                r = done.get((sc["name"], arm, t))
                if r is None: break
                ms.append({"role": "assistant", "content": r["kept_in_history"]})
                if t < turns - 1: ms.append({"role": "user", "content": LINE[arm]})
            msgs.append(ms)
        torch.manual_seed(2000 + b0)
        for t in range(turns):
            idx = [j for j, (si, sc, arm) in enumerate(batch) if (sc["name"], arm, t) not in done]
            if not idx: continue
            t0 = time.time(); prompts = [tok.apply_chat_template(msgs[j], tokenize=False, add_generation_prompt=True) for j in idx]
            res = gen(prompts, cap)
            texts = [tok.decode(new, skip_special_tokens=False) for _, new, _ in res]
            need = [k for k, tx in enumerate(texts) if "</think>" not in tx]                     # thinking not closed at the cap
            closing = gen([prompts[k] + texts[k] + "\n</think>\n\n" for k in need], close_cap) if need else []
            part = []
            for k, j in enumerate(idx):
                si, sc, arm = batch[j]; pid, new, hit = res[k]; text = texts[k]; forced = k in need
                if forced:
                    _, cnew, chit = closing[need.index(k)]; think, ans = text, tok.decode(cnew, skip_special_tokens=False); ans_ids = cnew
                else:
                    think, ans = text.split("</think>", 1); ans_ids = None; chit = hit
                kept = ans.strip()
                row = {"scenario": sc["name"], "kind": sc["kind"], "arm": arm, "turn": t, "user": msgs[j][-1]["content"], "prompt_ids": pid, "gen_ids": new,
                       "forced_close": forced, "close_ids": ans_ids, "ended_cleanly": bool(chit), "thinking": think.strip(), "answer": kept,
                       "kept_in_history": kept, "n_think_tokens": len(new) if forced else None, "n_new_tokens": len(new) + (len(ans_ids) if ans_ids else 0)}
                open(fn, "a").write(json.dumps(row, ensure_ascii=False) + "\n"); done[(sc["name"], arm, t)] = row; ntok += row["n_new_tokens"]
                part.append(row)
                msgs[j].append({"role": "assistant", "content": kept})
                if t < turns - 1: msgs[j].append({"role": "user", "content": LINE[arm]})
            pf = f"{A.out}/part_b{b0 // A.batch:03d}_t{t}_{int(time.time())}.jsonl"      # one small file per batch-turn, for the Mac to fetch as it lands
            open(pf + ".tmp", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part)); os.replace(pf + ".tmp", pf)
            log(f"batch {b0 // A.batch} ({batch[0][2]}) turn {t}: {len(idx)} convs, {time.time() - t0:.0f}s, forced-closed {len(need)}, "
                f"total {ntok} tokens, {ntok / max(time.time() - t00, 1):.0f} tok/s overall")
    log("REJ2_GEN_DONE")


if __name__ == "__main__":
    main()
