"""rej2_neur_units.py: build the units file for the NEURON recording run, on the Mac, from the conversations already fetched.
Uses rej2_read_vm.py's own build_units (so the token ids, swaps and checks are the same code as last night), keeps the swap conditions
(turn 1 and 7, each follow-up line, prompt on and off = 36 conds), and CHECKS every unit's length against last night's recordings.
Bluey, 22 Nov 2026."""
import sys, os, json, glob, numpy as np
os.makedirs("neur", exist_ok=True)
rows = [l for d in ("rej2", "rej2b", "rej2c") for f in sorted(glob.glob(f"out/{d}/part_*.jsonl")) for l in open(f)]
open("neur/conv.jsonl", "w").write("".join(rows))
sys.argv = ["x", "--out", "neur", "--data", ".", "--conv", "neur/conv.jsonl"]
src = open("rej2_read_vm.py").read(); exec(src[:src.index("def main():")])
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); U = build_units(tok)
keep = {k: v for k, v in U.items() if k.replace("s0_", "")[:2] in ("t1", "t7")}; assert len(keep) == 36, sorted(keep)
bad = 0
for k, v in keep.items():
    v.sort(key=lambda u: u["si"]); assert [u["si"] for u in v] == list(range(34)), k
    old = {}
    for d in ("rej2", "rej2b", "rej2c"):
        z = np.load(f"out/{d}/rd__final__{k}.npz"); old.update({int(s): int(n) for s, n in zip(z["si"], z["seqlen"])})
    bad += sum(old[u["si"]] != len(u["ids"]) for u in v)
print("conds", len(keep), "units", sum(map(len, keep.values())), "length mismatches against last night:", bad, "max length", max(len(u["ids"]) for v in keep.values() for u in v)); assert bad == 0
json.dump({k: [dict(name=u["name"], si=u["si"], ids=u["ids"], a=u["a"], b=u["b"]) for u in v] for k, v in keep.items()}, open("neur/units_neur.json", "w"))
print("wrote neur/units_neur.json", os.path.getsize("neur/units_neur.json") // 2 ** 20, "MB")
