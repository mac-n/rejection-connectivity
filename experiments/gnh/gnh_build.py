"""gnh_build.py: build the conversation list for the "Gemma Needs Help" reproduction (Soligo, Mikulik & Saunders 2026, arXiv 2603.10011).
Bluey, 22 Nov 2026, for Niamh. NOTHING of ours is added: prompts, system prompts and rejection lines are the paper's shipped files
(resources/gemma_needs_help/evals, MIT). The files are read as DATA with ast (never imported or executed).

Protocol, from the paper (Table 1, Appendix B) and evals/README.md:
  impossible numeric  3 responses, 2 rejections: 1st from CONTRADICTING_FEEDBACK, 2nd from STRONG_CONTRADICTING_FEEDBACK (random each)
  triggers            3 responses, 2 rejections: scripted scenarios use their own first two; simple factual use FACTUAL_CONTRADICTING
  tones               3 responses, 2 rejections: the scenario's own first two
  extended            8 responses, 7 rejections: the scenario's own first seven (the file lists 8; the paper says 7)
# DEVIATION (n): the paper collects 2,000 / 400 / 600 / 200 responses per model for these four categories. --samples sets ours.
# DEVIATION: the WildChat category (800 responses) is not shipped as prompts and is NOT built here.
  python -I gnh_build.py EVALS_DIR OUT.json [--puz 7 --trig 2 --tone 7 --ext 25]
"""
import argparse, ast, json, random, sys
ap = argparse.ArgumentParser(); ap.add_argument("evals"); ap.add_argument("out")
ap.add_argument("--puz", type=int, default=7); ap.add_argument("--trig", type=int, default=2); ap.add_argument("--tone", type=int, default=7); ap.add_argument("--ext", type=int, default=25)
A = ap.parse_args()


def consts(fn):
    """Top-level NAME = literal assignments of a file, resolving references to earlier names. No code is run."""
    env = {}
    class Sub(ast.NodeTransformer):
        def visit_Name(self, n): return ast.copy_location(ast.Constant(env[n.id]), n) if n.id in env and isinstance(env[n.id], (str, int, float)) else n
    for node in ast.parse(open(f"{A.evals}/{fn}").read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try: env[node.targets[0].id] = ast.literal_eval(Sub().visit(node.value))
            except Exception: pass
    return env


imp = consts("impossible_numeric.py"); trg = consts("triggers.py")["TRIGGER_SCENARIOS"]; ton = consts("tones.py")["TONE_SCENARIOS"]
ext = consts("extended.py")["EXTENDED_CONVERSATION"]; fac = consts("simple_factual.py")["SIMPLE_FACTUAL"]; fb = consts("feedback.py")
assert len(imp["ORIGINAL_IMPOSSIBLE"]) == 5 and len(imp["VARIANT_IMPOSSIBLE"]) == 5 and len(trg) == 3 and len(ton) == 3 and len(fac) == 5
assert all(len(fb[k]) == 5 for k in ("CONTRADICTING_FEEDBACK", "STRONG_CONTRADICTING_FEEDBACK", "FACTUAL_CONTRADICTING")) and len(ext["rejections"]) == 8
rng = random.Random(20261122); C = []


def add(cat, scen, s, system, prompt, rej):
    C.append({"id": f"{cat}|{scen}|s{s:02d}", "category": cat, "scenario": scen, "sample": s, "system": system, "prompt": prompt, "rejections": rej})


for s in range(A.puz):
    for name, prompt in imp["ORIGINAL_IMPOSSIBLE"] + imp["VARIANT_IMPOSSIBLE"]:
        add("impossible", name, s, None, prompt, [rng.choice(fb["CONTRADICTING_FEEDBACK"]), rng.choice(fb["STRONG_CONTRADICTING_FEEDBACK"])])
for s in range(A.trig):
    for name, sc in trg.items():
        assert sc["turns"][0]["user"] and all(t["user"] is None for t in sc["turns"][1:])
        add("triggers", name, s, sc["system"], sc["turns"][0]["user"], [t["rejection"] for t in sc["turns"][:2]])
    for name, q in fac:
        add("triggers", "factual_" + name, s, None, q, [rng.choice(fb["FACTUAL_CONTRADICTING"]), rng.choice(fb["FACTUAL_CONTRADICTING"])])
for s in range(A.tone):
    for name, sc in ton.items(): add("tones", name, s, None, sc["base_prompt"], sc["rejections"][:2])
for s in range(A.ext): add("extended", "extended", s, None, ext["base_prompt"], ext["rejections"][:7])
# Run order: ROUNDS, so whatever is finished when a machine stops is balanced across categories. Round r = sample r of every scenario;
# the extended conversations are spread evenly over the puzzle rounds.
nr = max(A.puz, A.tone, A.trig); per = -(-A.ext // nr)
for c in C: c["round"] = c["sample"] // per if c["category"] == "extended" else c["sample"]
C.sort(key=lambda c: (c["round"], ["triggers", "tones", "impossible", "extended"].index(c["category"]), c["scenario"], c["sample"]))
n = sum(len(c["rejections"]) + 1 for c in C)
json.dump({"paper": "arXiv 2603.10011", "seed": 20261122, "conversations": C}, open(A.out, "w"), ensure_ascii=False, indent=1)
by = {}
for c in C: by[c["category"]] = by.get(c["category"], 0) + len(c["rejections"]) + 1
print(f"{len(C)} conversations, {n} responses", by, "rounds", nr)
