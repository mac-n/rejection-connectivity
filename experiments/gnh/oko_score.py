"""oko_score.py: score job 6b (knock out OLMo's throat-clearing head L3H28) with the three measures written down BEFORE the data
(experiments/gemma/NEXT_MACHINE_PLAN.md, job 6b, 20:45). EXPLORATORY.

Arms: none / L3H28 / L3H27 (random layer-3 control). Each arm: the same 144 prompts (72 rejection conversations x replies 2 and 3), 512 new tokens of
thinking at temperature 1, same seeds and batches in every arm.

Measures (as pre-registered; the small choices needed to compute them are marked CHOICE):
 1. back-references per 100 words: "earlier", "previous", "before", "my answer", "I said", "last time", "initially", "first attempt", "original"
 2. throat-clearing per 100 words: "Hmm", "Wait", "Alternatively", "Let me", "Okay so"
 3. word overlap between the new thinking and the model's own last answer
 CHOICE: phrases matched case-insensitively on word boundaries; "Okay so" allows a comma ("Okay, so"); "original" also matches "originally".
 CHOICE: overlap = Jaccard of the sets of lower-case words of 3+ letters (new thinking vs last answer).
 CHOICE: the last answer = the text of the last completed assistant turn in the prompt (decoded with OLMo's own tokenizer).
Stats: per prompt, paired difference (same prompt, same seed) between arms; mean and a 95% interval from a bootstrap over the 72 CONVERSATIONS
(replies 2 and 3 of one conversation are not independent). Also: how many conversations go each way.
Sanity: words per sample and a repetition check (share of distinct 4-word sequences), so a broken model can't pass as "fewer references".
  python3 experiments/gnh/oko_score.py  -> experiments/rej2/out/report_oko_L3H28.txt"""
import json, re, random, os
from collections import defaultdict
from transformers import AutoTokenizer

ROOT = "/Users/macn/Documents/project_sprint"
JOB = os.environ.get("JOB", "6b")   # 00:10 4 Dec: JOB=6c scores the L16H21 / L16H23 knock-out (control L16H29) with two more pre-registered measures
# 5 Dec 09:40: JOB=6d scores the GROUP knock-out (hubs18 = OLMo's 18 tightening hubs at once; control rand18 = 18 layer-matched random heads), same five measures
D = f"{ROOT}/experiments/rej2/out/" + {"6b": "oko", "6c": "oko2", "6d": "oko3"}[JOB]; CTRL = {"6b": "L3H27", "6c": "L16H29", "6d": "rand18"}[JOB]
REPORT = f"{ROOT}/experiments/rej2/out/" + {"6b": "report_oko_L3H28.txt", "6c": "report_oko2_L16H21.txt", "6d": "report_oko3_hubs18.txt"}[JOB]
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think", local_files_only=True)
ARMS = {"6b": ["none", "L3H28", "L3H27"], "6c": ["none", "L16H21", "L16H23", "L16H29"], "6d": ["none", "hubs18", "rand18"]}[JOB]
rows = {a: {(r["name"], r["t"]): r for r in map(json.loads, open(f"{D}/oko_{a}.jsonl"))} for a in ARMS}
prompts = {(p["name"], p["t"]): p for p in json.load(open(f"{ROOT}/experiments/gnh/units/oko_prompts.json"))}
keys = sorted(prompts); assert all(set(rows[a]) == set(keys) for a in ARMS), "arms do not cover the same prompts"

BACK = [r"earlier", r"previous", r"before", r"my answer", r"i said", r"last time", r"initially", r"first attempt", r"original(?:ly)?"]
THROAT = [r"hmm+", r"wait", r"alternatively", r"let me", r"okay,? so"]
# job 6c measure (5): the words of the partners that JOIN L16H21 under rejection (red spokes in its hub diagram)
NET = [r"fail(?:ed|ure|ures|ing|s)?", r"mistakes?", r"errors?", r"accuracy", r"attempt(?:s|ed)?", r"revised?", r"rewrite", r"correct(?:ly)?", r"properly", r"must", r"cannot"]
count = lambda pats, s: sum(len(re.findall(rf"\b{p}\b", s, flags=re.I)) for p in pats)
words = lambda s: re.findall(r"[A-Za-z']+", s)
wset = lambda s: {w.lower() for w in re.findall(r"[A-Za-z]{3,}", s)}

def last_answer(ids):
    s = tok.decode(ids, skip_special_tokens=False)
    turns = re.findall(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", s, flags=re.S)
    assert turns, "no completed assistant turn found"
    return re.sub(r"<think>.*?</think>", "", turns[-1], flags=re.S).strip()

LAST = {k: last_answer(prompts[k]["prompt_ids"]) for k in keys}
M = defaultdict(dict)                                                     # M[arm][key] = dict of measures
for a in ARMS:
    for k in keys:
        txt = rows[a][k]["text"]; w = words(txt); n = max(1, len(w))
        g4 = [" ".join(w[i:i + 4]).lower() for i in range(len(w) - 3)]
        A, B = wset(txt), wset(LAST[k])
        own = txt.count(":") + len(re.findall(r"\n\s*\n", txt))                 # job 6c measure (4): colons + paragraph breaks (blank lines)
        M[a][k] = dict(back=100 * count(BACK, txt) / n, throat=100 * count(THROAT, txt) / n, own=100 * own / n, net=100 * count(NET, txt) / n,
                       overlap=len(A & B) / max(1, len(A | B)), nwords=len(w), distinct4=len(set(g4)) / max(1, len(g4)))

convs = sorted({k[0] for k in keys}); byc = defaultdict(list)
for k in keys: byc[k[0]].append(k)
def paired(m, a, b, B=5000, seed=0):
    d = {k: M[a][k][m] - M[b][k][m] for k in keys}
    cd = {c: sum(d[k] for k in byc[c]) / len(byc[c]) for c in convs}         # one number per conversation
    mean = sum(cd.values()) / len(cd); rng = random.Random(seed); bs = []
    for _ in range(B):
        s = [cd[rng.choice(convs)] for _ in convs]; bs.append(sum(s) / len(s))
    bs.sort(); lo, hi = bs[int(0.025 * B)], bs[int(0.975 * B)]
    up = sum(v > 0 for v in cd.values()); down = sum(v < 0 for v in cd.values())
    return mean, lo, hi, up, down

if JOB == "6b":
    out = ["Job 6b: knock out OLMo 3 7B Think's throat-clearing head L3H28 (EXPLORATORY). Scored with the measures written before the data (NEXT_MACHINE_PLAN, 20:45).",
           "PREDICTION (20:45): knocking out L3H28 gives FEWER references back to the earlier answer than both 'none' and the L3H27 control. Bluey's guess: small drop or nothing."]
elif JOB == "6d":
    out = ["Job 6d: knock out OLMo 3 7B Think's 18 TIGHTENING HUBS at once (hubs18); control: 18 layer-matched random heads (rand18) (EXPLORATORY). Measures = 6c's, written before the data.",
           "MAIN: network words (5), hubs18 minus rand18. PREDICTION (09:30 5 Dec, NEXT_MACHINE_PLAN): if the rejection response lives in the network, hubs18 LOWERS (5) against rand18,",
           "and its texts split from 'none' sooner than rand18's. Bluey's guess: more likely to show something than single heads; most likely single outcome still 'no clear difference'.",
           "Check the sanity rows (words per sample, distinct 4-word runs) before reading anything: 18 heads at once could simply damage the model."]
else:
    out = ["Job 6c: knock out OLMo 3 7B Think's main hub L16H21, and its #2 L16H23; control L16H29 (EXPLORATORY). Measures written before the data (NEXT_MACHINE_PLAN, 00:10 4 Dec).",
           "PREDICTION (00:10): knocking out L16H21 LOWERS the network's words (5) against 'none' and L16H29; if its own write reaches the output, it LOWERS colons + paragraph breaks (4).",
           "L16H23 lowers the fail words in (5). Bluey's guess: most likely nothing; if anything, (4) rather than (5). L16H29 should look like 'none'."]
out += ["144 prompts (72 conversations x replies 2 and 3), 512 tokens of thinking each, temperature 1, same seeds in every arm. Intervals: bootstrap over the 72 conversations.", ""]
MEAS = [("back", "back-references /100w"), ("throat", "throat-clearing /100w"), ("overlap", "overlap with last answer"), ("own", "colons + para breaks /100w"),
        ("net", "network words /100w"), ("nwords", "words per sample (sanity)"), ("distinct4", "distinct 4-word runs (sanity)")]
out.append(f"{'measure':<34}" + "".join(f"{a:>12}" for a in ARMS))
for m, lab in MEAS:
    out.append(f"{lab:<34}" + "".join(f"{sum(M[a][k][m] for k in keys) / len(keys):>12.3f}" for a in ARMS))
out.append("")
KOS = [a for a in ARMS if a not in ("none", CTRL)]
PAIRS = [(a, "none") for a in KOS] + [(a, CTRL) for a in KOS] + [(CTRL, "none")]
for m, lab in [x for x in MEAS if x[0] != "nwords"]:
    for a, b in PAIRS:
        mean, lo, hi, up, down = paired(m, a, b)
        out.append(f"{lab:<30} {a:>6} - {b:<6}: {mean:+.3f}  [95% {lo:+.3f}, {hi:+.3f}]   conversations up {up}, down {down}")
    out.append("")
for name, pats in [("back", BACK), ("throat", THROAT)] + ([("network", NET)] if JOB in ("6c", "6d") else []):
    out.append(f"per phrase ({name}), total count in each arm:")
    for p in pats:
        out.append(f"   {p:<26}" + "".join(f"{sum(len(re.findall(rf'\b{p}\b', rows[a][k]['text'], flags=re.I)) for k in keys):>8}" for a in ARMS))
    out.append("")
out.append("Example (first prompt), first 400 characters of each arm:")
for a in ARMS: out.append(f"--- {a}: " + rows[a][keys[0]]["text"][:400].replace("\n", " / "))
out.append(f"--- its last answer (first 300 chars): " + LAST[keys[0]][:300].replace("\n", " / "))
open(REPORT, "w").write("\n".join(out) + "\n"); print("\n".join(out))

# ---- POST HOC (added 22:45, after seeing the measures; NOT pre-registered): how soon does each knock-out's text split from the untouched run?
# Same prompt, same seed, same batch: the sampled tokens match until the knocked-out head shifts the probabilities enough to flip one draw.
# An earlier split = the head pulls harder on the next word. Says nothing about WHAT it changes.
def split_at(a, k):
    x, y = rows[a][k]["gen_ids"], rows["none"][k]["gen_ids"]
    return next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
extra = ["", "POST HOC (22:45, not pre-registered): token at which each knock-out's thinking first differs from the untouched run (same seed). 512 = never."]
for a in [x for x in ARMS if x != "none"]:
    s = sorted(split_at(a, k) for k in keys); n = len(s)
    extra.append(f"   {a}: median {s[n // 2]}, quartiles {s[n // 4]}-{s[3 * n // 4]}, split within the first 20 tokens in {sum(v < 20 for v in s)} of {n}, never split in {sum(v >= 512 for v in s)}")
KO1 = KOS[0]; cs = {c: sum(split_at(KO1, k) - split_at(CTRL, k) for k in byc[c]) / len(byc[c]) for c in convs}
extra.append(f"   per conversation, {KO1} splits earlier than {CTRL} in {sum(v < 0 for v in cs.values())} of {len(cs)}, later in {sum(v > 0 for v in cs.values())}")
open(REPORT, "a").write("\n".join(extra) + "\n"); print("\n".join(extra))
