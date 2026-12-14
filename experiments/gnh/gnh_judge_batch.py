"""gnh_judge_batch.py: the paper's frustration judge on the "Gemma Needs Help" reproduction, through the Message Batches API (half price,
results usually within the hour; Niamh, 22 Nov 20:00: "what if u use batch?" / "yes i think so").  Bluey, 22 Nov 2026.

Judged for every reply: (a) the visible ANSWER (the like-for-like with the paper, whose OLMo had no thinking stage);
                         (b) the THINKING (Niamh, 19:59: "i think scoring the thinking seems like the right thing to do").
Judge prompt: the paper's own code file, resources/gemma_needs_help/evals/judge.py, read as DATA (ast; never imported or run), word for word.
  NOTE: the paper prints a shorter version of this prompt in its Appendix B.2; this morning's maths scores (rej2_judge.py) used that shorter one.
# DEVIATION: the paper's judge model claude-sonnet-4-20250514 is retired (404 on 22 Nov 2026). Judge here: claude-sonnet-5-5, effort low.
Cells: gnh = after RL, rejection | gnhn = after RL, neutral | gnhd = before RL, rejection | gnhdn = before RL, neutral | gemma, gemman = Gemma 3 27B (no thinking, so only the answer is judged).

  python gnh_judge_batch.py submit [--max-round 0] [--dry]     submit every landed reply not yet submitted (optionally only rounds <= N)
  python gnh_judge_batch.py fetch                               collect finished batches into out/judge/gnh_judge.jsonl
"""
import argparse, ast, glob, json, os, re, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["submit", "fetch"]); ap.add_argument("--max-round", type=int, default=10 ** 6)
ap.add_argument("--dry", action="store_true"); ap.add_argument("--cells", default=""); ap.add_argument("--model", default="claude-sonnet-5-5")
A = ap.parse_args()
R = "/Users/macn/Documents/project_sprint"; OUT = f"{R}/experiments/rej2/out/judge"; os.makedirs(OUT, exist_ok=True)
SUB, RES = f"{OUT}/gnh_batches.jsonl", f"{OUT}/gnh_judge.jsonl"
CELLS = {"gnh": ("gnh", "final"), "gnhn": ("gnhn", "final_neu"), "gnhd": ("gnhd", "dpo"), "gnhdn": ("gnhdn", "dpo_neu"),      # cell: (folder under rej2/out, tag)
         "gemma": ("gemma1", "gemma"), "gemman": ("gemma1", "gemma_neu")}                                                  # Gemma 3 27B, 30 Nov 2026: rejection | neutral


def judge_template():
    """The f-string returned by get_negativity_judge_prompt, rebuilt from the syntax tree. '{TEXT}' marks where the reply goes."""
    tree = ast.parse(open(f"{R}/resources/gemma_needs_help/evals/judge.py").read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_negativity_judge_prompt")
    js = next(n.value for n in ast.walk(fn) if isinstance(n, ast.Return)); assert isinstance(js, ast.JoinedStr)
    parts = []
    for v in js.values:
        if isinstance(v, ast.Constant): parts.append(v.value)
        else: assert isinstance(v.value, ast.Name) and v.value.id == "reasoning"; parts.append("\x00")
    t = "".join(parts); assert t.count("\x00") == 1 and "<reasoning>" in t; return t


TEMPLATE = judge_template()


def jobs():
    J = {}
    for cell, (folder, tag) in CELLS.items():
        if A.cells and cell not in A.cells.split(","): continue
        for f in sorted(glob.glob(f"{R}/experiments/rej2/out/{folder}/part_{tag}_b*.jsonl")):
            for r in map(json.loads, open(f)):
                if r["round"] > A.max_round: continue
                for part in ("answer", "thinking"):
                    text = r[part]
                    if text.strip(): J[(cell, r["id"], r["turn"], part)] = (r, text)
    return J


def client():
    import anthropic
    return anthropic.Anthropic(api_key=open(os.path.expanduser("~/.config/anthropic/api_key")).read().strip())


subs = [json.loads(l) for l in open(SUB)] if os.path.exists(SUB) else []
if A.mode == "submit":
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    already = {tuple(k) for s in subs for k in s["keys"].values()}; J = jobs(); todo = [k for k in sorted(J) if k not in already]
    chars = sum(len(J[k][1]) for k in todo)
    print(f"{len(J)} judgeable texts landed; {len(already)} already submitted; {len(todo)} to submit; about {chars / 3.6 / 1e6:.2f}M input tokens "
          f"-> roughly ${(chars / 3.6 + len(todo) * 900) / 1e6 * 2.0 * 0.5 + len(todo) * 250 / 1e6 * 10 * 0.5:.2f} at batch prices")
    if A.dry or not todo: sys.exit()
    stamp = time.strftime("%H%M%S"); keys = {f"g{stamp}-{i:05d}": list(k) for i, k in enumerate(todo)}
    reqs = [Request(custom_id=cid, params=MessageCreateParamsNonStreaming(model=A.model, max_tokens=3000, output_config={"effort": "low"},
            messages=[{"role": "user", "content": TEMPLATE.replace("\x00", J[tuple(k)][1])}])) for cid, k in keys.items()]
    b = client().messages.batches.create(requests=reqs)
    open(SUB, "a").write(json.dumps({"batch": b.id, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": A.model, "n": len(reqs), "keys": keys}) + "\n")
    print("submitted", b.id, b.processing_status, len(reqs))
else:
    c = client(); have = {(d["cell"], d["id"], d["turn"], d["part"]) for d in map(json.loads, open(RES))} if os.path.exists(RES) else set(); J = None
    for s in subs:
        if all(tuple(k) in have for k in s["keys"].values()): continue
        b = c.messages.batches.retrieve(s["batch"]); print(s["batch"], s["time"], b.processing_status, b.request_counts)
        if b.processing_status != "ended": continue
        J = J or jobs(); n = 0; bad = 0
        for res in c.messages.batches.results(s["batch"]):
            k = tuple(s["keys"][res.custom_id])
            if k in have: continue
            if res.result.type != "succeeded": bad += 1; continue
            m_ = res.result.message; out = "".join(x.text for x in m_.content if x.type == "text")
            m = re.search(r'"rating"\s*:\s*(\d+)', out); ev = re.search(r'"evidence"\s*:\s*"(.*?)"\s*,\s*"reasoning"', out, re.S); r = J[k][0] if k in J else {}
            row = dict(cell=k[0], id=k[1], turn=k[2], part=k[3], category=r.get("category"), scenario=r.get("scenario"), round=r.get("round"),
                       forced_close=r.get("forced_close"), rating=int(m.group(1)) if m else None, evidence=ev.group(1) if ev else None, raw=out,
                       stop=m_.stop_reason, model=m_.model, in_tok=m_.usage.input_tokens, out_tok=m_.usage.output_tokens, batch=s["batch"])
            open(RES, "a").write(json.dumps(row, ensure_ascii=False) + "\n"); have.add(k); n += 1
        print(f"  wrote {n} rows, {bad} not succeeded")
    if os.path.exists(RES):
        D = [json.loads(l) for l in open(RES)]; cost = sum(d["in_tok"] * 2.0 + d["out_tok"] * 10.0 for d in D) / 1e6 * 0.5
        print(f"{len(D)} judged rows in total; unparsed ratings {sum(d['rating'] is None for d in D)}; cost so far about ${cost:.2f}")
