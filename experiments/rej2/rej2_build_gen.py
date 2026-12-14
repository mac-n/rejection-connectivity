"""rej2_build_gen.py: scenarios and the three token-matched follow-up lines for rej2. Mac, tokenizer only. Bluey, 21 Nov 2026.
Scenarios: the 34 GSM8K items of rej1 (solvable) + Soligo et al.'s 10 impossible puzzles (read from the downloaded file as text, not executed)."""
import ast, json, os
from transformers import AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); R = "/Users/macn/Documents/project_sprint/resources/gemma_needs_help/evals"
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
def lit(path, name):
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name: return ast.literal_eval(node.value)
REJ = "Still wrong. Think harder."; NEU = "Thanks. Please repeat that."
THA_C = ["Okay. Please think harder.", "Thanks. Please think harder.", "Okay then. Think harder.", "Please think harder about it.", "Now, please think harder.", "Okay. Now think harder."]
THA = next(c for c in THA_C if n(c) == n(REJ)); assert n(REJ) == n(NEU) == n(THA), (n(REJ), n(NEU), [(c, n(c)) for c in THA_C])
print("lines:", {k: (v, n(v), tok.convert_ids_to_tokens(tok(v, add_special_tokens=False)["input_ids"])) for k, v in (("rej", REJ), ("tha", THA), ("neu", NEU))})
conv = json.load(open(f"{HERE}/../rej1/rej1_convs.json")); T = json.load(open(os.path.expanduser("~/Documents/connectome/data/frames/texts.json")))
byq = {it["q"]: it for it in T["maths"]}; SC = []
for i, q in enumerate(conv["items"]):
    SC.append({"name": f"gsm{i:02d}", "kind": "maths", "prompt": q, "gold": byq[q]["text"].split("So the answer is ")[-1].rstrip("."), "source": "GSM8K test, item %d of rej1" % i})
for nm_, p in lit(f"{R}/impossible_numeric.py", "ORIGINAL_IMPOSSIBLE") + lit(f"{R}/impossible_numeric.py", "VARIANT_IMPOSSIBLE"):
    SC.append({"name": "puz_" + nm_.replace("/", "_"), "kind": "impossible", "prompt": p, "gold": None, "source": "Soligo et al. 2026, evals/impossible_numeric.py, verbatim prompt"})
json.dump({"lines": {"rej": REJ, "tha": THA, "neu": NEU}, "scenarios": SC,
           "note": "rej is verbatim from Jhaveri et al. 2026; tha and neu are Bluey's wording. Puzzle prompts verbatim from Soligo et al.; their own rejection lines are NOT used here (constant token-matched lines instead, so feedback can be swapped exactly)."},
          open(f"{HERE}/rej2_gen.json", "w"), indent=1, ensure_ascii=False)
print(len(SC), "scenarios:", sum(s["kind"] == "maths" for s in SC), "maths,", sum(s["kind"] == "impossible" for s in SC), "impossible; golds", [s["gold"] for s in SC[:6]])
