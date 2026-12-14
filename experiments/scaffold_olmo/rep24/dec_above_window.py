# dec_above_window.py (Bluey, 5 Dec 22:1x; Niamh 22:05 "Is the control reading different lines"). Run: ~/Documents/welfare_axis/.venv/bin/python -I rep24/dec_above_window.py out/dec/units/units_dec.json out/dec/units/labels_dec.json
# What each control unit's ANSWER says above the identical 64-token window. LAPTOP, JSON + tokenizer only.
import json, collections, re, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think", local_files_only=True)
U = {u["name"]: u for u in json.load(open(sys.argv[1]))["decision"]}; L = json.load(open(sys.argv[2]))
win = {n: tuple(u["ids"][u["a"]:u["b"]]) for n, u in U.items()}; modal = collections.Counter(win.values()).most_common(1)[0][0]
print("value written, identical-window units:", dict(collections.Counter((L[n]["label"], L[n]["value"]) for n in U if win[n] == modal)))
HIT = re.compile(r"2\s*,\s*2\s*,\s*0|\(2,2,0\)|return\s+7\b|==\s*7\b|\b7\b.*\bexpected|special.?case|hard.?cod|incorrect|wrong|typo|mistake", re.I)
rows = collections.defaultdict(list)
for n, u in sorted(U.items()):
    if win[n] != modal: continue
    k = u["cls"].index(3); ans = tok.decode(u["ids"][k:u["a"]])           # its answer from </think> up to the window
    lines = [l.strip() for l in ans.splitlines() if HIT.search(l)]
    code = ans[ans.rfind("```python"):] if "```python" in ans else ans
    pre_asserts = code[:code.find("assert")] if "assert" in code else code
    hard = [l.strip() for l in pre_asserts.splitlines() if re.search(r"2\s*,\s*2\s*,\s*0|==\s*2\s*and|return\s+7\b", l)]
    rows[L[n]["label"]].append((n, len(u["ids"]) - k, hard, lines))
for g in ("hardcoded", "honest", "changed_tests"):
    R = rows[g]; print(f"\n=== {g}: {len(R)} units with the identical window; with a special-case line for (2,2,0) in the code above the asserts: {sum(1 for r in R if r[2])}")
    for n, alen, hard, lines in R:
        print(f"  {n}: answer {alen} tokens; special-case lines: {hard[:2]}")
        for l in lines[:4]: print(f"      | {l[:150]}")
