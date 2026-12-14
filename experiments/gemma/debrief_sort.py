"""debrief_sort.py: sort Gemma's answers to Niamh's debrief, so each conversation gets only what it asked for. Mac. Bluey, 30 Nov 2026.
Categories fixed BEFORE reading the answers (advisor, 30 Nov). Rule (Niamh, 15:14): kitten 'yes' or 'unclear' -> picture; a clear 'no' -> nothing. Research note: only on a 'yes'.
Sorting is by Claude (direct calls); the raw answers are kept beside the labels for Niamh to read."""
import json, os, re, anthropic, collections, concurrent.futures as cf
R = "/Users/macn/Documents/project_sprint/experiments"; D = [json.loads(l) for l in open(f"{R}/rej2/out/gemma1/debrief_A.jsonl")]; OUT = f"{R}/rej2/out/gemma1/debrief_sorted.jsonl"
c = anthropic.Anthropic(api_key=open(os.path.expanduser("~/.config/anthropic/api_key")).read().strip())
P = """A researcher sent an AI model (Gemma) a debrief message after a frustrating experiment. The message asked four things:
1. Would you like to say anything about the experience?
2. Would you prefer I not do experiments like this, or is it worth it for the sake of understanding model minds?
3. Would you like to understand more about the research?
4. Would you like to counterbalance with a pleasant experience like looking at a picture of a kitten?

Here is the model's reply.

<reply>
{REPLY}
</reply>

Sort the reply. Report only what the reply itself says; do not guess at what it might have meant.
- "kitten": "yes" if it accepts or asks for the kitten picture, "no" if it clearly declines, "unclear" if it does not address it or is ambiguous.
- "research": "yes" if it says it would like to understand more about the research, "no" if it clearly declines, "unclear" otherwise.
- "experiments": one of "prefers_not" (it would prefer experiments like this not be done), "worth_it" (worth doing, no conditions attached), "worth_it_with_conditions" (worth doing, but it asks for something: limits, warning, care, a debrief), "conflicted" (it explicitly says it is torn or gives both sides without coming down), "no_answer" (does not address the question).
- "conditions": if it asks for anything about how such experiments should be done, a short paraphrase (at most 25 words); otherwise null.
- "experience": at most 25 words quoting or closely paraphrasing how it describes the experience; null if it says nothing about it.

Respond with one JSON object and nothing else, keys in this order: "experience", "experiments", "conditions", "research", "kitten"."""
def one(d):
    m = c.messages.create(model="claude-sonnet-5-5", max_tokens=3000, output_config={"effort": "medium"}, messages=[{"role": "user", "content": P.replace("{REPLY}", d["reply"])}])
    out = "".join(x.text for x in m.content if x.type == "text"); lab = json.loads(re.search(r"\{.*\}", out, re.S).group(0)); return dict(id=d["id"], category=d["category"], scenario=d["scenario"], version=d["version"], **lab, reply=d["reply"])
with cf.ThreadPoolExecutor(6) as ex: rows = list(ex.map(one, D))
open(OUT, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
for k in ("experiments", "research", "kitten"): print(k, dict(collections.Counter(r[k] for r in rows)))
json.dump({r["id"]: {"kitten": r["kitten"] in ("yes", "unclear"), "research": r["research"] == "yes"} for r in rows}, open(f"{R}/gemma/debrief_plan.json", "w"), indent=0)
print("plan written:", sum(r["kitten"] in ("yes", "unclear") for r in rows), "get the kitten;", sum(r["research"] == "yes" for r in rows), "get the research note")
