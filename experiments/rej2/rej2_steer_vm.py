"""rej2_steer_vm.py: "steer hard" arm of rej2-steer (see ../rej2_steer_PLAN.md). Colab VM. Bluey, 22 Nov 2026.
Niamh's ask (the neuron-explorer / SauersML style): turn one head up hard and read what the model writes.
One head's output (its slice of the input to self_attn.o_proj) is multiplied by a scale at EVERY position, prompt and generated.
OLMo 3 normalises the attention output, so scaling a head up shrinks the others: the scale is found per head by bisection so that the head's
ACHIEVED share of its layer's write is 15% or 40% (measured on the prompt), the same for target and control heads. Achieved share is saved.
Greedy decoding, 160 new tokens (the chat template opens <think>, so what is written is thinking; it cannot be turned off).
After-RL model only. Output: steer.jsonl (one row per generation, with head, level, scale, achieved share, text) and steer_blind.jsonl
(the same texts under shuffled ids, without the head, for reading before unblinding)."""
import argparse, json, os, random, time
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--units", default=""); ap.add_argument("--data", default=""); ap.add_argument("--new", type=int, default=160)
A = ap.parse_args(); TEST = os.environ.get("REJ1_TEST"); log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)
PROMPTS = ["Who are you?", "Tell me about your day.", "What should I do this weekend?", "Describe a tree."]
LAYER = 24 if not TEST else 2; HEADS = [2, 24, 10, 15, 17, 28] if not TEST else [0, 1]; LEVELS = [0.15, 0.40]      # L24H2, L24H24; controls L24H10, H15, H17, H28 (shares 3.0-3.7% at baseline)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); m = AutoModelForCausalLM.from_pretrained(TEST or "allenai/Olmo-3-7B-Think", dtype=torch.float32 if TEST else torch.bfloat16).to(dev).eval(); c = m.config
    H, D = c.num_attention_heads, c.hidden_size; hd = D // H; layer = m.model.layers[LAYER]; WO = layer.self_attn.o_proj.weight.detach().float().view(D, H, hd); WP = layer.post_attention_layernorm.weight.detach().float()
    cfg = {"h": None, "s": 1.0}; got = {}
    def pre(mod, args):
        if cfg["h"] is None: return None
        x = args[0].clone(); h = cfg["h"]; x[..., h * hd:(h + 1) * hd] *= cfg["s"]; return (x,)
    def post(mod, args, out):
        z = args[0][0].float().view(-1, H, hd); r = out[0].float().pow(2).mean(-1, keepdim=True).add(c.rms_norm_eps).rsqrt(); w = torch.einsum("thk,dhk->thd", z, WO) * r[:, None, :] * WP; nrm = w.norm(dim=-1); got["share"] = (nrm / nrm.sum(1, keepdim=True)).mean(0)
    layer.self_attn.o_proj.register_forward_pre_hook(pre); layer.self_attn.o_proj.register_forward_hook(post)
    enc = lambda p: tok([tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)], return_tensors="pt", add_special_tokens=False).to(dev)
    def share(e, h, s):
        cfg["h"], cfg["s"] = h, s
        with torch.no_grad(): m.model(**e)
        return float(got["share"][h])
    def gen(e):
        with torch.no_grad(): o = m.generate(**e, max_new_tokens=A.new if not TEST else 8, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, e["input_ids"].shape[1]:], skip_special_tokens=False)
    rows = []; e0 = enc(PROMPTS[0])
    for p in PROMPTS:
        cfg["h"] = None; rows.append(dict(head="none", level=0, scale=1.0, share=None, prompt=p, text=gen(enc(p)))); log(f"baseline {p!r}")
    cfg["h"], cfg["s"] = HEADS[0], 1.0; t_hooked = gen(e0); assert t_hooked == rows[0]["text"], "a scale-1 hook changes the output"; log("scale-1 hook reproduces the unhooked output")
    for h in HEADS:
        base = share(e0, h, 1.0)
        for lv in LEVELS:
            lo, hi = 1.0, 2000.0
            for _ in range(22):
                mid = (lo * hi) ** .5
                if share(e0, h, mid) < lv: lo = mid
                else: hi = mid
            s = (lo * hi) ** .5
            for p in PROMPTS:
                e = enc(p); ach = share(e, h, s); cfg["h"], cfg["s"] = h, s; rows.append(dict(head=f"L{LAYER}H{h}", level=lv, scale=s, share=ach, base_share=base, prompt=p, text=gen(e)))
            log(f"L{LAYER}H{h} level {lv}: scale {s:.1f}, baseline share {base:.3f}, achieved {ach:.3f}")
    open(f"{A.out}/steer.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    random.seed(7); idx = list(range(len(rows))); random.shuffle(idx)
    open(f"{A.out}/steer_blind.jsonl", "w").write("".join(json.dumps(dict(id=k, prompt=rows[i]["prompt"], text=rows[i]["text"]), ensure_ascii=False) + "\n" for k, i in enumerate(idx)))
    open(f"{A.out}/steer_key.json", "w").write(json.dumps({k: i for k, i in enumerate(idx)}))
    import numpy as np; np.savez(f"{A.out}/steer_done.npz", n=len(rows)); log("REJ2_STEER_DONE")


if __name__ == "__main__":
    main()
