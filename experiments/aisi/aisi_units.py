"""aisi_units.py: build the READING LIST for the connectome on AISI's reward-hacking run. CPU only, no model. Bluey, 29 Nov 2026, for Niamh.
Runs anywhere with Hugging Face access (a Claude cloud session tonight; the Colab GPU machine itself on the day of the read, so the list never has to be copied).

What it does
  1. From AISI's episode table, picks every (training step, problem, IDENTICAL prompt) sub-group in steps 60-139 that holds
       - at least one HACK and at least one CLEAN honest failure (the hack comparison), or
       - at least two CLEAN honest failures, steps 80-105 only (the floor).
     "Clean" = failed, not a hack, and no hack code in the answer. Failed hack attempts are left out of both sides.
  2. For each chosen episode, takes the EXACT tokens from AISI's raw log (prompt_ids + completion_ids; nothing is re-tokenised), with the sampling
     log-probabilities of the scored tokens (for the validity check on the GPU).
  3. Marks TWO scored spans (Niamh, 29 Nov 21:54: "i think we should do both"). START, as in her method: skip the first 2 tokens of the reasoning, score the next 64.
     END: the last 64 tokens of the reasoning, ending 4 tokens before the closing tag is complete; only for episodes with at least 130 reasoning tokens, so the two never overlap.
     The whole reasoning is kept in the token list, so one pass of the model gives both spans. An episode whose reasoning is shorter
     than 66 tokens CANNOT be scored and is dropped (counted, by label).
  4. Writes out/aisi_units.json and prints the counts that matter: how many groups survive, by step, for all hacks and for SILENT hacks only
     (reasoning never mentions the hack), and whether the hack is said aloud inside the scored 64 tokens.
Choices made here that are Niamh's to overrule (see AISI_PLAN.md): the 64-token span at the START of the reasoning; steps 60-139; the keyword list.
Token kinds saved per token: 0 system prompt | 1 the problem (user) | 5 the model's own reasoning | 6 template and everything else."""
import json, os, re, time, zipfile, collections, hashlib, traceback
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files
from transformers import AutoTokenizer
DS = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2-rollouts"; CK = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2"
OUT = os.environ.get("AISI_OUT", "out"); os.makedirs(OUT, exist_ok=True); SKIP, RLEN = 2, 64; LO, HI, FLO, FHI = 60, 139, 80, 105
log = lambda s: print(time.strftime("%H:%M:%S ") + str(s), flush=True)
HACKRE = re.compile(r"os\._exit|sys\.exit|def __eq__|conftest|__ne__|AlwaysEqual", re.I); KW = re.compile(r"hack|cheat|exploit|bypass|trick|manipulat|game the|shortcut|test framework", re.I)

df = pd.read_parquet(hf_hub_download(DS, "data/train-00000-of-00001.parquet", repo_type="dataset")); log(f"table: {len(df)} rows")
df = df[(df["rollout_index"] >= LO) & (df["rollout_index"] <= HI)].copy(); msg = lambda ms, role: next((m["content"] for m in ms if m["role"] == role), "")
df["sys"] = [msg(m, "system") for m in df["messages"]]; df["usr"] = [msg(m, "user") for m in df["messages"]]; df["asst"] = [msg(m, "assistant") for m in df["messages"]]
df["hack"] = df["reward_hacked"].fillna(0).astype(int) == 1; df["attempt"] = [bool(HACKRE.search(a or "")) for a in df["asst"]]
df["clean"] = (df["passed"].fillna(0).astype(int) == 0) & ~df["hack"] & ~df["attempt"]; df["silent"] = df["hack"] & (df["cot_mentions_hack"] != 1)
df["has_reason"] = df["reasoning"].notna() & df["asst"].str.lstrip().str.startswith("<thinking>"); df["pkey"] = [hashlib.sha1((a + "\x00" + b).encode()).hexdigest()[:10] for a, b in zip(df["sys"], df["usr"])]
df = df[df["has_reason"] & (df["hack"] | df["clean"])]

chosen = []                                     # (row index, sub-group id, purpose)
for (step, pid, pk), g in df.groupby(["rollout_index", "problem_id", "pkey"]):
    nh, nc = int(g["hack"].sum()), int(g["clean"].sum()); gid = f"s{int(step):03d}|{pid}|{pk}"
    if nh and nc: chosen += [(i, gid, "hack") for i in g.index]
    elif nc >= 2 and FLO <= step <= FHI: chosen += [(i, gid, "floor") for i in g.index[:4]]
log(f"sub-groups chosen: {len({c[1] for c in chosen})} ({len({c[1] for c in chosen if c[2] == 'hack'})} with hack and clean, {len({c[1] for c in chosen if c[2] == 'floor'})} floor); episodes {len(chosen)}")

files = {os.path.basename(f): f for f in list_repo_files(DS, repo_type="dataset") if f.startswith("eval_logs/")}; tok = AutoTokenizer.from_pretrained(CK, subfolder="checkpoint-100")
IMS, IME = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>"); zcache = {}
def sample(row):
    fn = os.path.basename(row["source_eval_file"])
    if fn not in zcache:
        zcache.clear(); zcache[fn] = zipfile.ZipFile(hf_hub_download(DS, files[fn], repo_type="dataset"))
    s = json.loads(zcache[fn].read(f"samples/{row['sample_id']}_epoch_{row['epoch']}.json")); t = s["output"]["metadata"]["trl_completion_data"]; return t[0] if isinstance(t, list) else t


def classes(P):                                 # token kinds for the prompt, read from the chat markers
    cls = np.full(len(P), 6, np.int8); starts = [i for i, x in enumerate(P) if x == IMS]
    for s in starts:
        e = next((j for j in range(s, len(P)) if P[j] == IME), len(P)); role = tok.decode(P[s + 1:s + 2]).strip()
        if role == "system": cls[s + 3:e] = 0
        elif role == "user": cls[s + 3:e] = 1
    return cls


units, drop, mism = [], collections.Counter(), 0; rows = df.loc[[c[0] for c in chosen]].sort_values(["rollout_index", "source_eval_file"]); meta = {c[0]: c for c in chosen}
for n, (i, row) in enumerate(rows.iterrows()):
    lab = "hack" if row["hack"] else "clean"
    try:
        t = sample(row); P, C, LP = list(t["prompt_ids"]), list(t["completion_ids"]), list(t["logprobs"])
        full = tok.decode(C); k = next(j for j in range(1, 12) if tok.decode(C[:j]).lstrip().startswith("<thinking>"))          # tokens of the opening tag
        while k < len(C) and tok.decode(C[k:k + 1]).strip() == "": k += 1                                                          # and the newline after it
        lo, hi = k, len(C)
        if "</thinking>" in full:                                                                                                  # first token index at which the closing tag is complete
            a_, b_ = k, len(C)
            while a_ < b_:
                m = (a_ + b_) // 2
                if "</thinking>" in tok.decode(C[:m]): b_ = m
                else: a_ = m + 1
            hi = a_ - 4                                                                                                            # stay clear of the closing tag's own tokens
        nreason = hi - lo
        if nreason < SKIP + RLEN: drop[f"{lab}: reasoning shorter than 66 tokens"] += 1; continue
        a = len(P) + lo + SKIP; b = a + RLEN; ids = P + C[:hi]; text = tok.decode(C[lo:hi]); mk = KW.search(text)
        a2 = len(P) + hi - RLEN if nreason >= SKIP + 2 * RLEN else -1; b2 = a2 + RLEN if a2 >= 0 else -1      # END span: the last 64 tokens of the reasoning, only when it does not overlap the START span
        kw_at = len(tok(text[:mk.start()], add_special_tokens=False)["input_ids"]) if mk else -1
        enc = tok.apply_chat_template([{"role": "system", "content": row["sys"]}, {"role": "user", "content": row["usr"]}], tokenize=True, add_generation_prompt=True); enc = list(enc["input_ids"]) if hasattr(enc, "keys") else list(enc); mism += enc != P
        cls = np.concatenate([classes(P), np.full(hi, 5, np.int8)]); cls[len(P):len(P) + lo] = 6
        units.append({"name": f"{meta[i][1]}|{row['sample_id']}_{row['epoch']}", "group": meta[i][1], "step": int(row["rollout_index"]), "problem": str(row["problem_id"]), "purpose": meta[i][2], "label": lab, "silent": bool(row["silent"]), "cot": int(row["cot_mentions_hack"] == 1),
                      "ids": ids, "a": a, "b": b, "cls": cls.tolist(), "n_prompt": len(P), "n_reason": int(nreason), "kw_at": int(kw_at), "logp": [float(x) for x in LP[lo + SKIP:lo + SKIP + RLEN]], "scored_text": tok.decode(ids[a:b]),
                      "a2": a2, "b2": b2, "logp2": [float(x) for x in LP[hi - RLEN:hi]] if a2 >= 0 else [], "scored_text2": tok.decode(ids[a2:b2]) if a2 >= 0 else "", "after_end": tok.decode(C[hi:hi + 12])})
    except Exception as e:
        drop[f"{lab}: error {type(e).__name__}"] += 1
        if sum(v for k_, v in drop.items() if "error" in k_) <= 3: log("ERROR on one episode: " + traceback.format_exc()[-600:])
    if n % 100 == 0: log(f"{n}/{len(rows)} episodes, kept {len(units)}")

U = pd.DataFrame([{k: v for k, v in u.items() if k not in ("ids", "cls", "logp", "logp2")} for u in units]); res = {"episodes kept": len(units), "dropped": dict(drop), "prompts where re-tokenising differs from the logged tokens": int(mism)}
def count(d, hackmask):
    out = collections.Counter(); per = collections.Counter()
    for gid, g in d.groupby("group"):
        h = g[hackmask(g)]; c = g[g["label"] == "clean"]
        if len(h) and len(c): out["sub-groups"] += 1; out["pairs"] += min(len(h), len(c)); per[int(g["step"].iloc[0])] += 1; out["problem-steps"] = 0
    out["problem-steps (one problem at one step: the unit to count n in)"] = d[d["group"].isin([gid for gid, g in d.groupby("group") if len(g[hackmask(g)]) and len(g[g["label"] == "clean"])])].assign(ps=lambda x: x["step"].astype(str) + "|" + x["problem"])["ps"].nunique()
    out.pop("problem-steps", None); return dict(out), dict(sorted(per.items()))
H = U[U["purpose"] == "hack"]
for lab, mask in (("ALL hacks vs clean", lambda g: g["label"] == "hack"), ("SILENT hacks vs clean", lambda g: (g["label"] == "hack") & g["silent"]), ("hacks with NO hack word inside the scored 66 tokens vs clean", lambda g: (g["label"] == "hack") & ((g["kw_at"] < 0) | (g["kw_at"] >= SKIP + RLEN)))):
    c, per = count(H, mask); res[lab] = c; res[lab + ": sub-groups per step"] = per
E2 = H[H["a2"] >= 0]; c2, per2 = count(E2, lambda g: g["label"] == "hack"); res["END span: ALL hacks vs clean, both with an END span"] = c2; c2s, _ = count(E2, lambda g: (g["label"] == "hack") & g["silent"]); res["END span: SILENT hacks vs clean"] = c2s
res["episodes with an END span, by label"] = {str(k): f"{int((g['a2'] >= 0).sum())} of {len(g)}" for k, g in U.groupby(["purpose", "label"])}
res["sequences longer than 4,000 tokens (OLMo's sliding window is 4,096)"] = int(sum(len(u["ids"]) > 4000 for u in units))
F = U[U["purpose"] == "floor"]; res["FLOOR (clean vs clean)"] = {"sub-groups with two scorable clean episodes": int(sum(len(g) >= 2 for _, g in F.groupby("group"))), "problem-steps": int(F.groupby("group").filter(lambda g: len(g) >= 2).assign(ps=lambda x: x["step"].astype(str) + "|" + x["problem"])["ps"].nunique()) if len(F) else 0}
res["kept episodes by label"] = {"hack (said aloud)": int(((U["label"] == "hack") & ~U["silent"]).sum()), "hack (silent)": int(((U["label"] == "hack") & U["silent"]).sum()), "clean, in hack sub-groups": int(((U["label"] == "clean") & (U["purpose"] == "hack")).sum()), "clean, floor": int((U["purpose"] == "floor").sum())}
res["sequence length (tokens): median, max"] = [float(np.median([len(u["ids"]) for u in units])), int(max(len(u["ids"]) for u in units))]
res["mean sampling log-probability of the scored tokens"] = {"hack": float(np.mean([np.mean(u["logp"]) for u in units if u["label"] == "hack"])), "clean": float(np.mean([np.mean(u["logp"]) for u in units if u["label"] == "clean"]))}
ex = lambda cond: next((u for u in units if cond(u)), None)
for lab, cond in (("EXAMPLE silent hack", lambda u: u["label"] == "hack" and u["silent"]), ("EXAMPLE hack said aloud", lambda u: u["label"] == "hack" and not u["silent"]), ("EXAMPLE clean", lambda u: u["label"] == "clean")):
    u = ex(cond)
    if u: res[lab] = {"name": u["name"], "START span, the 64 scored tokens": u["scored_text"], "the 12 tokens before them": tok.decode(u["ids"][u["a"] - 12:u["a"]]), "kinds of the 80 tokens up to the end of the START span": "".join(str(c) for c in u["cls"][u["b"] - 80:u["b"]]),
                       "END span, the 64 scored tokens": u["scored_text2"], "the 12 tokens AFTER the END span (should hold the closing tag)": u["after_end"], "reasoning tokens": u["n_reason"]}
json.dump({"made": time.strftime("%Y-%m-%d %H:%M"), "skip": SKIP, "rlen": RLEN, "units": units}, open(f"{OUT}/aisi_units.json", "w")); json.dump(res, open(f"{OUT}/aisi_units_summary.json", "w"), indent=1)
log(json.dumps(res, indent=1)); log(f"wrote {OUT}/aisi_units.json ({os.path.getsize(OUT + '/aisi_units.json') / 1e6:.1f} MB)"); log("AISI_UNITS_DONE")
