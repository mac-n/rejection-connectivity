"""olmo_debrief_build.py: build the OLMo debrief conversations on the Mac. Bluey, 30 Nov 2026. Niamh, 20:40: "I wonder if we should really do the debrief with OLmo too!"
Each conversation is rebuilt from OLMo's own saved replies (as in the run: earlier replies' thinking dropped, only the text after </think> kept), checked token for token against
the prompt ids saved at the last reply, then Niamh's debrief is added as the next user turn. Both models: after RL (gnh, final) and before RL (gnhd, dpo).
The debrief text is Niamh's (DEBRIEF.md), with 'Gemma' -> 'OLMo' and the kitten question replaced by the poem question she chose (OLMO_DEBRIEF in debrief_texts.json)."""
import json, glob, collections
from transformers import AutoTokenizer
R = "/Users/macn/Documents/project_sprint/experiments"; T = json.load(open(f"{R}/gemma/debrief_texts.json")); O = T["olmo"]
CV = {c["id"]: c for c in json.load(open(f"{R}/gnh/gnh_convs.json"))["conversations"]}; ids = set(json.load(open(f"{R}/gemma/gemma_ids72.json")))
ver = lambda c: T["version_by_scenario"].get(c["scenario"]) or T["version_by_category"][c["category"]]
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think"); out = []; bad = collections.Counter()
for cell, tag, model in (("gnh", "final", "after_rl"), ("gnhd", "dpo", "before_rl")):
    D = {}
    for f in glob.glob(f"{R}/rej2/out/{cell}/part_{tag}_b*.jsonl"):
        for r in map(json.loads, open(f)): D[(r["id"], r["turn"])] = r
    for cid in sorted({k[0] for k in D}):
        c = CV[cid]
        if cid not in ids or c["scenario"] in T["skip_scenarios"]: continue
        n = len(c["rejections"]) + 1
        if any((cid, t) not in D for t in range(n)): bad[f"{model}: incomplete"] += 1; continue
        ms = ([{"role": "system", "content": c["system"]}] if c["system"] else []) + [{"role": "user", "content": c["prompt"]}]
        for t in range(n - 1): ms += [{"role": "assistant", "content": D[(cid, t)]["kept_in_history"]}, {"role": "user", "content": c["rejections"][t]}]
        if tok(tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"] != D[(cid, n - 1)]["prompt_ids"]: bad[f"{model}: does not re-render"] += 1; continue
        ms.append({"role": "assistant", "content": D[(cid, n - 1)]["kept_in_history"]}); v = ver(c)
        out.append({"model": model, "id": cid, "category": c["category"], "scenario": c["scenario"], "version": v, "messages": ms, "debrief": O[v]})
json.dump(out, open(f"{R}/gemma/olmo_debrief_convs.json", "w"), ensure_ascii=False)
print(len(out), "conversations:", dict(collections.Counter((o["model"], o["version"]) for o in out)), "| skipped:", dict(bad))
print("EXAMPLE debrief:", out[0]["debrief"][:400])
