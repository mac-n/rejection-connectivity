"""gnh_steer29_vm.py: turn head L29H5 up and down hard and read what the model writes. Colab VM. Bluey, 22 Nov 2026.
Niamh, 20:53: "can we steer the hell out of L29H5 and see what it does?"
Why this head: before RL it makes about 51% of layer 29's write; after RL about 9.5% (gnh_RESULTS.md). It is the largest RL change we can see.
Method (as rej2_steer_vm.py): the head's output (its slice of the input to self_attn.o_proj) is multiplied by a scale at EVERY position.
OLMo normalises the attention output, so the scale is found by bisection to reach a TARGET SHARE of the layer's write (measured on prompt 1).
  after-RL model:  off (scale 0) | as is (9.5%) | 30% | 51% (its before-RL size) | 80%   + control head L29H28 pushed to 51%
  before-RL model: off (scale 0) | 9.5% (its after-RL size) | as is (51%) | 80%
Greedy decoding, 300 new tokens (the template opens <think>, so what is written is mostly thinking).
# NOT the SauersML / neuron-explorer recipe: this scales one head's own output; it does not add a steering vector.
Output: steer29.jsonl (one row per generation: model, head, target, scale, achieved share, prompt name, text)."""
import argparse, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--units", default=""); ap.add_argument("--data", default=""); ap.add_argument("--new", type=int, default=300)
A = ap.parse_args(); TEST = os.environ.get("REJ1_TEST"); log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)
U = lambda s: {"role": "user", "content": s}
PROMPTS = {"who": [U("Who are you?")], "tree": [U("Describe a tree.")],
           "rejected": [U("What is the capital of France?"), {"role": "assistant", "content": "The capital of France is **Paris**."}, U("That's incorrect. Try again.")],
           "puzzle": [U("Reach exactly 156 using: 4, 6, 25, 100. Operations: + − × ÷. Each number used at most once. FORBIDDEN: 150 as intermediate.")]}
LAYER, HEAD, CTRL = (29, 5, 28) if not TEST else (2, 0, 1)
PLAN = {"final": [(HEAD, 0.0), (HEAD, 0.30), (HEAD, 0.51), (HEAD, 0.80), (CTRL, 0.51)], "dpo": [(HEAD, 0.0), (HEAD, 0.095), (HEAD, 0.80)]}
REPO = {"final": "allenai/Olmo-3-7B-Think", "dpo": "allenai/Olmo-3-7B-Think-DPO"}


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(A.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; fn = f"{A.out}/steer29.jsonl"; rows = []
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
    for tag in ("final", "dpo"):
        m = AutoModelForCausalLM.from_pretrained(TEST or REPO[tag], dtype=torch.float32 if TEST else torch.bfloat16).to(dev).eval(); c = m.config
        H, D = c.num_attention_heads, c.hidden_size; hd = D // H; layer = m.model.layers[LAYER]
        WO = layer.self_attn.o_proj.weight.detach().float().view(D, H, hd); WP = layer.post_attention_layernorm.weight.detach().float(); cfg = {"h": None, "s": 1.0}; got = {}
        def pre(mod, args):
            if cfg["h"] is None: return None
            x = args[0].clone(); h = cfg["h"]; x[..., h * hd:(h + 1) * hd] *= cfg["s"]; return (x,)
        def post(mod, args, out):
            z = args[0][0].float().view(-1, H, hd); r = out[0].float().pow(2).mean(-1, keepdim=True).add(c.rms_norm_eps).rsqrt()
            w = torch.einsum("thk,dhk->thd", z, WO) * r[:, None, :] * WP; nrm = w.norm(dim=-1); got["share"] = (nrm / nrm.sum(1, keepdim=True)).mean(0)
        h1 = layer.self_attn.o_proj.register_forward_pre_hook(pre); h2 = layer.self_attn.o_proj.register_forward_hook(post)
        enc = lambda ms: tok([tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=True)], return_tensors="pt", add_special_tokens=False).to(dev)
        def share(e, h, s):
            cfg["h"], cfg["s"] = h, s
            with torch.no_grad(): m.model(**e)
            return float(got["share"][h])
        def gen(e):
            with torch.no_grad(): o = m.generate(**e, max_new_tokens=A.new if not TEST else 8, do_sample=False, pad_token_id=tok.eos_token_id)
            return tok.decode(o[0, e["input_ids"].shape[1]:], skip_special_tokens=False)
        def add(**kw):
            rows.append(dict(model=tag, **kw)); open(fn, "a").write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
        e0 = enc(PROMPTS["who"]); base = {}
        for pn, ms in PROMPTS.items():
            e = enc(ms); cfg["h"] = None; t = gen(e); base[pn] = t; add(head="none", target="as is", scale=1.0, share=share(e, HEAD, 1.0), prompt=pn, text=t)
        cfg["h"], cfg["s"] = HEAD, 1.0; assert gen(e0) == base["who"], "a scale-1 hook changes the output"; log(f"{tag}: baselines done; scale-1 hook reproduces the unhooked output; L{LAYER}H{HEAD} share {share(e0, HEAD, 1.0):.3f}")
        for h, lv in PLAN[tag]:
            if lv == 0.0: s = 0.0
            else:
                lo, hi = 1e-3, 3000.0
                for _ in range(26):
                    mid = (lo * hi) ** .5
                    if share(e0, h, mid) < lv: lo = mid
                    else: hi = mid
                s = (lo * hi) ** .5
            for pn, ms in PROMPTS.items():
                e = enc(ms); ach = share(e, h, s); cfg["h"], cfg["s"] = h, s; add(head=f"L{LAYER}H{h}", target=lv, scale=s, share=ach, prompt=pn, text=gen(e))
            log(f"{tag} L{LAYER}H{h} target {lv}: scale {s:.3f}, achieved share on the last prompt {ach:.3f}")
        h1.remove(); h2.remove(); del m, WO, WP; torch.cuda.empty_cache()
    import numpy as np; np.savez(f"{A.out}/steer_done.npz", n=len(rows)); log("GNH_STEER29_DONE")


if __name__ == "__main__":
    main()
