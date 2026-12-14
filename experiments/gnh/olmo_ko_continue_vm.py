"""olmo_ko_continue_vm.py: job 6b (Niamh 20:36/20:38): OLMo's thinking with one head knocked out, from the exact recorded prompts. Bluey, 3 Dec 2026.
For each prompt in --prompts ({name, t, prompt_ids}: the recorded history ending in "<think>"), sample --new tokens (temperature 1, no top-p/top-k), for each arm in --arms
("none", or heads like "L3H28"); knock-out = that head's slice of the o_proj input zeroed at every token. Same batches and seeds in every arm (paired).
Saves one jsonl per arm, row by row (resumable): <out>/oko_<arm>.jsonl with name, t, arm, gen_ids, text.
  python olmo_ko_continue_vm.py --prompts /content/data/oko_prompts.json --out /content/out/oko --arms none,L3H28,L3H27 [--new 512] [--batch 3] [--repo ...]"""
import argparse, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("--prompts"); ap.add_argument("--out"); ap.add_argument("--arms", default="none,L3H28,L3H27"); ap.add_argument("--new", type=int, default=512)
ap.add_argument("--batch", type=int, default=3); ap.add_argument("--repo", default="allenai/Olmo-3-7B-Think"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed-base", type=int, default=7700)
ap.add_argument("--sets", default=None)   # 5 Dec (job 6d): JSON {arm name: ["L16H21", ...]} -> that arm knocks out ALL those heads at once
A = ap.parse_args(); log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"; os.makedirs(A.out, exist_ok=True)
    P = json.load(open(A.prompts)); P = P[:A.limit] if A.limit else P
    SETS = {k: v for k, v in json.load(open(A.sets)).items() if not k.startswith("_")} if A.sets else {}
    order = sorted(range(len(P)), key=lambda i: len(P[i]["prompt_ids"]))                 # similar lengths together (less padding); the same order in every arm
    tok = AutoTokenizer.from_pretrained(A.repo); pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    m = AutoModelForCausalLM.from_pretrained(A.repo, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    c = getattr(m.config, "text_config", m.config); NL, H = c.num_hidden_layers, c.num_attention_heads; hd = getattr(c, "head_dim", None) or c.hidden_size // H
    layers = [mod for _, mod in m.named_modules() if isinstance(mod, torch.nn.ModuleList) and len(mod) == NL and hasattr(mod[0], "self_attn")]; assert len(layers) == 1; layers = layers[0]
    KO = {"on": None, "calls": 0}   # "on": {layer: [heads]} (one head = the 3-4 Dec single-head jobs; several = job 6d)
    def zero(mod, args, L):
        if KO["on"] is None or L not in KO["on"]: return None
        x = args[0].clone()
        for h in KO["on"][L]: x[..., h * hd:(h + 1) * hd] = 0
        KO["calls"] += 1; return (x,) + tuple(args[1:])
    for L, layer in enumerate(layers): layer.self_attn.o_proj.register_forward_pre_hook(lambda mod, args, L=L: zero(mod, args, L))
    eos = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} - {None})
    log(f"model {A.repo}: {NL} layers x {H} heads x {hd}; {len(P)} prompts; {A.new} new tokens; arms {A.arms}; batch {A.batch}")
    for arm in A.arms.split(","):
        heads = [] if arm == "none" else (SETS[arm] if arm in SETS else [arm])
        KO["on"] = None
        for hh in heads: KO["on"] = KO["on"] or {}; KO["on"].setdefault(int(hh[1:].split("H")[0]), []).append(int(hh.split("H")[1]))
        KO["calls"] = 0; log(f"arm {arm}: knocking out {len(heads)} head(s) in {len(KO['on'] or {})} layer(s): {KO['on']}")
        fn = f"{A.out}/oko_{arm}.jsonl"; done = {(r["name"], r["t"]) for r in map(json.loads, open(fn))} if os.path.exists(fn) else set()
        t0 = time.time(); ntok = 0
        for bi in range(0, len(order), A.batch):
            idx = order[bi:bi + A.batch]
            if all((P[i]["name"], P[i]["t"]) in done for i in idx): continue
            seqs = [P[i]["prompt_ids"] for i in idx]; ml = max(map(len, seqs))
            ids = torch.tensor([[pad] * (ml - len(s)) + s for s in seqs], device=dev); att = torch.tensor([[0] * (ml - len(s)) + [1] * len(s) for s in seqs], device=dev)
            torch.manual_seed(A.seed_base + bi)
            with torch.no_grad(): out = m.generate(input_ids=ids, attention_mask=att, max_new_tokens=A.new, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, eos_token_id=eos, pad_token_id=pad)
            with open(fn, "a") as f:
                for k, i in enumerate(idx):
                    g = out[k, ml:].tolist()
                    while g and g[-1] == pad: g.pop()
                    f.write(json.dumps({"name": P[i]["name"], "t": P[i]["t"], "arm": arm, "gen_ids": g, "text": tok.decode(g, skip_special_tokens=False)}) + "\n"); ntok += len(g)
            del out, ids, att
            if dev == "cuda": torch.cuda.empty_cache()
            if bi % (A.batch * 8) == 0: log(f"{arm}: {bi + len(idx)}/{len(order)} prompts, {ntok / max(time.time() - t0, 1):.0f} tok/s, hook calls {KO['calls']}")
        log(f"ARM_DONE {arm}: {time.time() - t0:.0f}s, hook calls {KO['calls']}")
    log("OKO_DONE")


if __name__ == "__main__":
    main()
