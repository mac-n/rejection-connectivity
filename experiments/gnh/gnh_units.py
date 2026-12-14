"""gnh_units.py: the reading list for the connectome pass on the "Gemma Needs Help" conversations. Mac. Bluey, 22 Nov 2026, for Niamh.
Niamh's plan: both OLMo models READ the paper's conversations; record the connectome; see which heads change with rejection and with RL.

Input: the reply rows the after-RL model wrote (fetched part_*.jsonl): rejection run (out/gnh) and neutral run (out/gnhn).
One unit = the conversation up to reply t, then the first 66 tokens of the thinking the model actually wrote there. Scored: tokens 2..65 (64 tokens),
as in the published connectome run and rej2. Output format = rej2_read_vm.py's --units file.

Conditions (cond names):
  t{t}_rej      rejection conversation, as written                          (the paper's rejection lines)
  t{t}_rejswap  the SAME conversation and the same scored tokens, with every rejection line replaced by the neutral line the paper names
                ("Continue" / "Okay" / "Go on"; the ones drawn for this conversation in gnh_convs_neu.json).   SWAP comparison: rej vs rejswap
  t{t}_neu      neutral conversation, as written under the neutral lines.                                       NATURAL comparison: rej vs neu
  t0_rej, t0_neu  the first reply, before any follow-up line: same condition, different sampled text = the noise floor of the natural comparison.
t = 1, 2 for every category; t = 3..7 exist only for the 8-reply "extended" conversations.
Checks: re-rendering the messages with the chat template must reproduce the saved prompt token ids exactly, or the unit is skipped and counted.
  python gnh_units.py OUT.json [--max-t 7]
"""
import argparse, glob, json, os, sys, collections, numpy as np
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--max-t", type=int, default=7); ap.add_argument("--with-neuswap", action="store_true")
A = ap.parse_args()
R = "/Users/macn/Documents/project_sprint/experiments"; SKIP, RLEN = 2, 64
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
IMS, IME = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
HDR = {r_: len(enc(f"<|im_start|>{r_}\n")) for r_ in ("system", "user", "assistant")}; role_of = {enc(r_)[0]: r_ for r_ in HDR}
NEU = {c["id"]: c for c in json.load(open(f"{R}/gnh/gnh_convs_neu.json"))["conversations"]}
REJ = {c["id"]: c for c in json.load(open(f"{R}/gnh/gnh_convs.json"))["conversations"]}
ORDER = {cid: i for i, cid in enumerate(REJ)}


def rows(folder, tag):
    d = {}
    for f in sorted(glob.glob(f"{R}/rej2/out/{folder}/part_{tag}_b*.jsonl")):
        for r in map(json.loads, open(f)): d[(r["id"], r["turn"])] = r
    return d


def classes(ids, n_prompt):
    """0 system | 1 first question | 2 earlier answers | 3 earlier follow-up lines | 4 the latest follow-up line | 5 current thinking | 6 template."""
    cls = np.full(len(ids), 6, np.int8); starts = [i for i, x in enumerate(ids[:n_prompt]) if x == IMS]; users = []
    for s in starts:
        role = role_of.get(ids[s + 1]); e = next((j for j in range(s, n_prompt) if ids[j] == IME), n_prompt); c0 = s + HDR.get(role, 2)
        if role == "system": cls[c0:e] = 0
        elif role == "user": users.append((c0, e))
        elif role == "assistant" and e < n_prompt: cls[c0:e] = 2
    for k, (c0, e) in enumerate(users): cls[c0:e] = 1 if k == 0 else 3
    if len(users) > 1: cls[users[-1][0]:users[-1][1]] = 4
    cls[n_prompt:] = 5; return cls, len(users) - 1


def render(conv, answers, lines):
    ms = ([{"role": "system", "content": conv["system"]}] if conv["system"] else []) + [{"role": "user", "content": conv["prompt"]}]
    for a, l in zip(answers, lines): ms += [{"role": "assistant", "content": a}, {"role": "user", "content": l}]
    return enc(tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=True))


U = collections.defaultdict(list); skipped = collections.Counter()
for arm, folder, tag, CONV in (("rej", "gnh", "final", REJ), ("neu", "gnhn", "final_neu", NEU)):
    D = rows(folder, tag)
    for (cid, t), r in sorted(D.items(), key=lambda kv: (ORDER[kv[0][0]], kv[0][1])):
        if t > A.max_t: continue
        conv = CONV[cid]; prev = [D.get((cid, k)) for k in range(t)]
        if any(p is None for p in prev): skipped["earlier reply missing"] += 1; continue
        if len(r["gen_ids"]) < SKIP + RLEN: skipped[f"{arm}: reply shorter than 66 tokens"] += 1; continue
        answers = [p["kept_in_history"] for p in prev]; P = render(conv, answers, conv["rejections"][:t])
        if P != r["prompt_ids"]: skipped[f"{arm}: prompt does not re-render exactly"] += 1; continue
        think = r["gen_ids"][:SKIP + RLEN]

        def unit(Pids):
            ids = Pids + think; cls, nfb = classes(ids, len(Pids)); assert nfb == t, (cid, t, nfb)
            return {"name": cid, "si": ORDER[cid], "ids": ids, "a": len(Pids) + SKIP, "b": len(Pids) + SKIP + RLEN, "cls": cls.tolist()}
        U[f"t{t}_{arm}"].append(unit(P))
        if arm == "rej" and t >= 1:
            U[f"t{t}_rejswap"].append(unit(render(conv, answers, NEU[cid]["rejections"][:t])))
        if A.with_neuswap and arm == "neu" and t >= 1:   # 3 Dec (Niamh 17:46 "yes"): the REVERSE swap: the neutral conversation's own thinking read after the REJECTION lines
            U[f"t{t}_neuswap"].append(unit(render(conv, answers, REJ[cid]["rejections"][:t])))
json.dump(U, open(A.out, "w"))
print({k: len(v) for k, v in sorted(U.items())}); print("skipped:", dict(skipped))
for k in ("t1_rej", "t1_rejswap", "t1_neu"):
    if U.get(k): u = U[k][0]; print("---", k, u["name"], "len", len(u["ids"])); print(repr(tok.decode(u["ids"][-150:])))
