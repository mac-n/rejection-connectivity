"""profile_units_rej1.py: turn rej1's scripted conversations into a units file for the head profiler (rej2_read_vm.py --units). Mac, tokenizer only.
Bluey, 21 Nov 2026. The profiler is general: any experiment can feed it by writing this same file:
  {cond: [{"name", "si", "ids", "a", "b", "cls"}]}   ids = the whole token sequence; [a, b) = the scored tokens; cls = a class per token:
  0 system prompt | 1 first question | 2 earlier answers | 3 earlier follow-up lines | 4 latest follow-up line | 5 current reply | 6 template | 7 probe question"""
import json, os, numpy as np
from transformers import AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); CV = json.load(open(f"{HERE}/../rej1/rej1_convs.json")); SKIP, RLEN = CV["skip"], CV["rlen"]
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
IMS, IME = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
HDR = {r: len(enc(f"<|im_start|>{r}\n")) for r in ("system", "user", "assistant")}; role_of = {enc(r)[0]: r for r in HDR}
def classes(ids, n_prompt):
    cls = np.full(len(ids), 6, np.int8); users = []
    for s in [i for i, x in enumerate(ids[:n_prompt]) if x == IMS]:
        role = role_of.get(ids[s + 1]); e = next((j for j in range(s, n_prompt) if ids[j] == IME), n_prompt); c0 = s + HDR.get(role, 2)
        if role == "system": cls[c0:e] = 0
        elif role == "user": users.append((c0, e))
        elif role == "assistant" and e < n_prompt: cls[c0:e] = 2
    for k, (c0, e) in enumerate(users): cls[c0:e] = 1 if k == 0 else 3
    if len(users) > 1: cls[users[-1][0]:users[-1][1]] = 4
    cls[n_prompt:] = 5; return cls, len(users) - 1
WANT = [f"s{s}_{c}" for s in (1, 0) for c in ("k0", "rej1", "neu1", "rej7", "neu7")]; U = {}
for c in CV["conds"]:
    if c["tag"] not in WANT: continue
    for i, (ids, s0) in enumerate(zip(c["ids"], c["start"])):
        cls, nfb = classes(ids, s0); assert nfb == c["k"], (c["tag"], nfb, c["k"])
        assert (cls == 0).sum() == (0 if c["sys"] == 0 else (cls == 0).sum()) and ((cls == 0).sum() > 30) == bool(c["sys"])
        U.setdefault(c["tag"], []).append({"name": f"gsm{i:02d}", "si": i, "ids": ids, "a": s0 + SKIP, "b": s0 + SKIP + RLEN, "cls": cls.tolist()})
json.dump(U, open(f"{HERE}/units_rej1.json", "w")); print({k: len(v) for k, v in U.items()}, f"{os.path.getsize(f'{HERE}/units_rej1.json') / 1e6:.1f} MB")
u = U["s1_rej7"][0]; print("classes, last 100 tokens of s1_rej7 item 0:", "".join(map(str, u["cls"][-100:]))); print(repr(tok.decode(u["ids"][u["a"] - 40:u["a"] + 6])))
print("class counts s1_rej7 item 0:", np.bincount(u["cls"], minlength=8).tolist(), "| s0_k0:", np.bincount(U["s0_k0"][0]["cls"], minlength=8).tolist())
