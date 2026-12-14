import json, glob, sys, tarfile, tempfile
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think", local_files_only=True)
d = tempfile.mkdtemp(); tarfile.open(sys.argv[1]).extractall(d, filter="data")
C = json.load(open(sys.argv[2]))
p = tok.apply_chat_template(C["contexts"]["before_answer_2"]["messages"], add_generation_prompt=True, tokenize=False)
print("prompt ends with:", repr(p[-60:]))
print("prompt tokens by template:", len(tok(p, add_special_tokens=False)["input_ids"]), "| logged:", C["contexts"]["before_answer_2"]["input_tokens_logged"])
for f in sorted(glob.glob(f"{d}/rep/B2/seed*.json")):
    r = json.load(open(f)); want = r["usage"]["completion_tokens"]
    best = None
    for joiner in ("</think>", "</think>\n", "</think>\n\n"):
        for pre in ("", "<think>"):
            n = len(tok(pre + r["reasoning"] + joiner + r["content"], add_special_tokens=False)["input_ids"])
            for extra in (0, 1):
                if best is None or abs(n + extra - want) < abs(best[0] - want): best = (n + extra, repr(pre), repr(joiner), extra)
    print(f"seed {r['seed']:2d}: generated {want}, re-split {best[0]} (diff {best[0]-want:+d}) using pre={best[1]} join={best[2]} +eos={best[3]}")
