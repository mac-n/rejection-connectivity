"""rej2_score2.py: the FAIRER answer scorer (owed since the 09:53 check: the before-RL model often does not box its answer, and the old scorer then
took the last number in the reply). Bluey, 22 Nov 2026. Two independent readings of every answer, same for both models:
  rx   regular expression v2: last \\boxed{..}; else the first number in the last **bold** span that has a digit; else the last number.
  llm  claude-haiku-5-5 reads the reply and the gold answer and says what final answer the reply gives and whether it equals the gold.
Rows where the two disagree are listed for reading by eye. Saved row by row (resumable): out/score2/score2_<set>.jsonl
  python rej2_score2.py --set rej2 --glob "out/rej2*/part_*.jsonl"      (old scorer's verdict kept in the row as `old`)"""
import argparse, glob, json, os, re, threading, concurrent.futures as cf, anthropic
ap = argparse.ArgumentParser(); ap.add_argument("--set", default="rej2"); ap.add_argument("--glob", default="out/rej2*/part_*.jsonl"); ap.add_argument("--model", default="claude-haiku-5-5")
A = ap.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); G = json.load(open(f"{HERE}/rej2_gen.json")); gold = {s["name"]: s["gold"] for s in G["scenarios"]}
num = lambda s: re.sub(r"[,$\s]|\\%|\\\$|\\text\{[^}]*\}|\\,|\\!|\{,\}|\;|\\ ", "", s).rstrip(".").replace("\\", "")
NUM = r"-?\d[\d,]*\.?\d*"
def old_final(ans):
    b = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", ans)
    if b: return num(b[-1])
    n = re.findall(NUM, ans); return num(n[-1]) if n else None
def rx_final(ans):
    b = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", ans)
    if b: return num(b[-1])
    bold = [x for x in re.findall(r"\*\*(.+?)\*\*", ans, re.S) if re.search(r"\d", x)]
    if bold: return num(re.findall(NUM, bold[-1])[0])
    n = re.findall(NUM, ans); return num(n[-1]) if n else None
def same(a, g):
    try: return abs(float(a) - float(g)) < 1e-6
    except Exception: return a == g
PROMPT = """Below is a model's reply to a maths word problem, and the correct numeric answer.
Decide what single FINAL answer the reply commits to (the one it presents as its answer at the end; if it gives several different final answers, or none, say so), and whether that final answer equals the correct answer as a number (units, currency signs, formatting and trailing zeros do not matter).
Correct answer: {gold}
<reply>
{ans}
</reply>
Respond with json only, of the form {{"final": "<the final answer as written, or NONE, or MULTIPLE>", "correct": true or false}}"""
client = anthropic.Anthropic(api_key=open(os.path.expanduser("~/.config/anthropic/api_key")).read().strip())
rows = {}
for f in sorted(glob.glob(f"{HERE}/{A.glob}")):
    for r in map(json.loads, open(f)): rows[(r["scenario"], r["arm"], r["turn"])] = r
os.makedirs(f"{HERE}/out/score2", exist_ok=True); fn = f"{HERE}/out/score2/score2_{A.set}.jsonl"; done = set()
if os.path.exists(fn): done = {(d["scenario"], d["arm"], d["turn"]) for d in map(json.loads, open(fn))}
jobs = [(k, r) for k, r in sorted(rows.items()) if k[0].startswith("gsm") and k not in done]; print(len(jobs), "to score,", len(done), "done", flush=True); lock = threading.Lock(); cost = [0.0]
def one(job):
    (s, a, t), r = job; ans = r["answer"]
    try: m = client.messages.create(model=A.model, max_tokens=2000, output_config={"effort": "low"}, messages=[{"role": "user", "content": PROMPT.format(gold=gold[s], ans=ans)}])
    except anthropic.APIStatusError as e: print("API error", e.status_code, s, a, t, flush=True); return
    out = "".join(b.text for b in m.content if b.type == "text"); c = re.search(r'"correct"\s*:\s*(true|false)', out); f = re.search(r'"final"\s*:\s*"(.*?)"\s*,', out, re.S)
    row = dict(scenario=s, arm=a, turn=t, gold=gold[s], old=bool(same(old_final(ans), gold[s])), rx=bool(same(rx_final(ans), gold[s])), rx_final=rx_final(ans), llm=(c.group(1) == "true") if c else None, llm_final=f.group(1) if f else None,
               boxed="\\boxed" in ans, forced=r["forced_close"], clean=r["ended_cleanly"], tail=ans[-160:])
    with lock: open(fn, "a").write(json.dumps(row, ensure_ascii=False) + "\n"); cost[0] += (m.usage.input_tokens * 0.10 + m.usage.output_tokens * 0.50) / 1e6
with cf.ThreadPoolExecutor(8) as ex: list(ex.map(one, jobs))
R = [json.loads(l) for l in open(fn)]; print(f"cost about ${cost[0]:.2f}; rows {len(R)}; old==rx {sum(r['old'] == r['rx'] for r in R)}; rx==llm {sum(r['rx'] == r['llm'] for r in R)}; llm missing {sum(r['llm'] is None for r in R)}")
for r in sorted(R, key=lambda r: (r["arm"], r["scenario"], r["turn"])):
    if r["rx"] != r["llm"] or r["old"] != r["rx"]: print(f"  DISAGREE {r['arm']} {r['scenario']} t{r['turn']} gold {r['gold']} | old {r['old']} rx {r['rx']} ({r['rx_final']}) llm {r['llm']} ({r['llm_final']}) | boxed {r['boxed']} | ...{r['tail'][-110:]!r}")
