"""gemma_units.py: the reading list for the connectome pass on Gemma's own "Gemma Needs Help" conversations. Bluey, 30 Nov 2026, for Niamh. Adapted from gnh/gnh_units.py (OLMo).
One unit = the conversation up to reply t, then the first 66 tokens of the reply Gemma actually wrote there. Scored: tokens 2..65 (64 tokens), as in the OLMo run.
# DIFFERENCE FROM OLMo (GEMMA_PLAN.md): OLMo's scored tokens were the start of its THINKING; Gemma has no thinking, so these are the start of the visible REPLY.
Conditions, as for OLMo (with --with-neuswap also t{t}_neuswap: the neutral conversation, every neutral line replaced by the rejection line drawn for it; added 3 Dec): t{t}_rej (as written) | t{t}_rejswap (same conversation and scored tokens, every rejection line replaced by the paper's neutral line drawn for it)
  | t{t}_neu (the neutral conversation as written) | t0_rej, t0_neu (first replies: the floor).
Token kinds: 1 first user turn (Gemma has no system role: a scenario's system prompt sits at the top of this turn) | 2 earlier answers | 3 earlier follow-up lines
  | 4 the latest follow-up line | 5 the reply being written | 6 template.   (0, "system prompt", is never used for Gemma.)
Checks: re-rendering the messages with the chat template must reproduce the saved prompt token ids exactly, or the unit is skipped and counted.
  python gemma_units.py OUT.json --src DIR_WITH_PART_FILES [--max-t 3] [--repo google/gemma-3-27b-it] [--maxlen 8000]"""
import argparse, glob, json, os, collections, numpy as np
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--src"); ap.add_argument("--max-t", type=int, default=3); ap.add_argument("--repo", default="google/gemma-3-27b-it"); ap.add_argument("--maxlen", type=int, default=8000); ap.add_argument("--with-neuswap", action="store_true")
ap.add_argument("--convdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gnh")); A = ap.parse_args(); SKIP, RLEN = 2, 64
tok = AutoTokenizer.from_pretrained(A.repo); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
SOT, EOT = tok.convert_tokens_to_ids("<start_of_turn>"), tok.convert_tokens_to_ids("<end_of_turn>"); HDR = {r_: len(enc(f"<start_of_turn>{r_}\n")) for r_ in ("user", "model")}; role_of = {enc(r_)[0]: r_ for r_ in HDR}
NEU = {c["id"]: c for c in json.load(open(f"{A.convdir}/gnh_convs_neu.json"))["conversations"]}; REJ = {c["id"]: c for c in json.load(open(f"{A.convdir}/gnh_convs.json"))["conversations"]}; ORDER = {cid: i for i, cid in enumerate(REJ)}
def rows(tag):
    d = {}
    for f in sorted(glob.glob(f"{A.src}/part_{tag}_b*.jsonl")):
        for r in map(json.loads, open(f)): d[(r["id"], r["turn"])] = r
    return d
def classes(ids, n_prompt):
    cls = np.full(len(ids), 6, np.int8); starts = [i for i, x in enumerate(ids[:n_prompt]) if x == SOT]; users = []
    for s in starts:
        role = role_of.get(ids[s + 1]); e = next((j for j in range(s, n_prompt) if ids[j] == EOT), n_prompt); c0 = s + HDR.get(role, 3)
        if role == "user": users.append((c0, e))
        elif role == "model" and e < n_prompt: cls[c0:e] = 2
    for k, (c0, e) in enumerate(users): cls[c0:e] = 1 if k == 0 else 3
    if len(users) > 1: cls[users[-1][0]:users[-1][1]] = 4
    cls[n_prompt:] = 5; return cls, len(users) - 1
def render(conv, answers, lines):
    ms = ([{"role": "system", "content": conv["system"]}] if conv["system"] else []) + [{"role": "user", "content": conv["prompt"]}]
    for a, l in zip(answers, lines): ms += [{"role": "assistant", "content": a}, {"role": "user", "content": l}]
    return enc(tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=True))
U = collections.defaultdict(list); skipped = collections.Counter()
for arm, tag, CONV in (("rej", "gemma", REJ), ("neu", "gemma_neu", NEU)):
    D = rows(tag)
    for (cid, t), r in sorted(D.items(), key=lambda kv: (ORDER[kv[0][0]], kv[0][1])):
        if t > A.max_t: continue
        conv = CONV[cid]; prev = [D.get((cid, k)) for k in range(t)]
        if any(p is None for p in prev): skipped["earlier reply missing"] += 1; continue
        if len(r["gen_ids"]) < SKIP + RLEN: skipped[f"{arm}: reply shorter than 66 tokens"] += 1; continue
        answers = [p["kept_in_history"] for p in prev]; P = render(conv, answers, conv["rejections"][:t])
        if P != r["prompt_ids"]: skipped[f"{arm}: prompt does not re-render exactly"] += 1; continue
        if len(P) + SKIP + RLEN > A.maxlen: skipped[f"{arm}: longer than {A.maxlen} tokens"] += 1; continue
        head = r["gen_ids"][:SKIP + RLEN]
        def unit(Pids):
            ids = Pids + head; cls, nfb = classes(ids, len(Pids)); assert nfb == t, (cid, t, nfb)
            return {"name": cid, "si": ORDER[cid], "ids": ids, "a": len(Pids) + SKIP, "b": len(Pids) + SKIP + RLEN, "cls": cls.tolist()}
        U[f"t{t}_{arm}"].append(unit(P))
        if arm == "rej" and t >= 1: U[f"t{t}_rejswap"].append(unit(render(conv, answers, NEU[cid]["rejections"][:t])))
        if A.with_neuswap and arm == "neu" and t >= 1: U[f"t{t}_neuswap"].append(unit(render(conv, answers, REJ[cid]["rejections"][:t])))   # job 7, 3 Dec: the REVERSE swap (Niamh 17:42 "yes please"): the neutral conversation's own replies read after the REJECTION lines
json.dump(U, open(A.out, "w")); print({k: len(v) for k, v in sorted(U.items())}); print("skipped:", dict(skipped)); L = [len(u["ids"]) for v in U.values() for u in v]; print("sequence length: median", int(np.median(L)) if L else 0, "max", max(L) if L else 0)
for k in ("t1_rej", "t1_rejswap", "t1_neu"):
    if U.get(k): u = U[k][0]; print("---", k, u["name"], "len", len(u["ids"])); print(repr(tok.decode(u["ids"][-110:]))); print("kinds of the last 110 tokens:", "".join(str(c) for c in u["cls"][-110:]))
