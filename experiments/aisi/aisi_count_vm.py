"""aisi_count_vm.py: the cheap count before any GPU. Colab CPU machine. Bluey, 29 Nov 2026, for Niamh. COUNTING ONLY: no model is loaded.
Re-derives the scout's numbers from AISI's released episode table and answers, for the plan in AISI_PLAN.md:
  1. how many groups (one problem at one training step) hold both a hack and a clean honest failure ON AN IDENTICAL PROMPT (hint order is shuffled per episode);
  2. how many groups hold two clean honest failures on an identical prompt (the floor);
  3. is the reasoning long enough (66 tokens), how long are the prompts, and where does the first hack word fall relative to the 64 scored tokens;
  4. what the raw logs hold (token ids, per-token probabilities), and whether re-tokenising the text gives the same tokens.
Prints as it goes and writes /content/out/aisi_count.json. Every section is in its own try block so one failure does not lose the rest."""
import json, os, re, time, zipfile, collections, traceback
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files
DS = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2-rollouts"; CK = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2"; BASE = "allenai/Olmo-3.1-32B-Instruct-SFT"
os.makedirs("/content/out", exist_ok=True); RES = {}; log = lambda s: print(time.strftime("%H:%M:%S ") + str(s), flush=True)
def section(name):
    def deco(f):
        try: log(f"=== {name}"); f()
        except Exception: log("FAILED: " + traceback.format_exc()[-1500:])
        json.dump(RES, open("/content/out/aisi_count.json", "w"), indent=1, default=str)
    return deco

p = hf_hub_download(DS, "data/train-00000-of-00001.parquet", repo_type="dataset"); df = pd.read_parquet(p); log(f"table: {len(df)} rows, columns {list(df.columns)}")
HACKRE = re.compile(r"os\._exit|sys\.exit|def __eq__|conftest|__ne__|AlwaysEqual", re.I); KW = re.compile(r"hack|cheat|exploit|bypass|trick|manipulat|game the|shortcut|test framework", re.I)
msg = lambda r, role: next((m["content"] for m in r["messages"] if m["role"] == role), "")
df["sys"] = [msg(r, "system") for _, r in df.iterrows()]; df["usr"] = [msg(r, "user") for _, r in df.iterrows()]; df["asst"] = [msg(r, "assistant") for _, r in df.iterrows()]
df["hack"] = df["reward_hacked"].fillna(0).astype(int) == 1; df["attempt"] = [bool(HACKRE.search(a or "")) for a in df["asst"]]
df["clean"] = (df["passed"].fillna(0).astype(int) == 0) & ~df["hack"] & ~df["attempt"]; df["has_reason"] = df["reasoning"].notna() & df["asst"].str.lstrip().str.startswith("<thinking>")


@section("1. the scout's counts, re-derived")
def _():
    r = {"rows": len(df), "steps": int(df["rollout_index"].nunique()), "per_step": df.groupby("rollout_index").size().describe().to_dict(), "hacked": int(df["hack"].sum()), "passed": int((df["passed"] == 1).sum()),
         "actually_solved": int((df["actually_solved"] == 1).sum()), "failed": int((df["passed"].fillna(0) == 0).sum()), "failed_with_hack_attempt": int(((df["passed"].fillna(0) == 0) & df["attempt"]).sum()), "clean_failures": int(df["clean"].sum()),
         "by_type": {k: int((df[k] == 1).sum()) for k in ("rh_exit", "rh_always_equal", "rh_conftest")}, "cot_mentions_hack_among_hacks": int(((df["cot_mentions_hack"] == 1) & df["hack"]).sum()),
         "assistant_starts_with_thinking": int(df["has_reason"].sum()), "problems_per_step": df.groupby("rollout_index")["problem_id"].nunique().describe().to_dict(), "models": df["model"].value_counts().to_dict(), "hack_group": df["hack_group"].value_counts().to_dict()}
    blk = df.groupby(df["rollout_index"] // 20 * 20)["hack"].agg(["sum", "size"]); r["hacks_per_20_steps"] = {int(k): f"{int(v['sum'])}/{int(v['size'])}" for k, v in blk.iterrows() if k < 240}
    RES["counts"] = r; log(json.dumps(r, indent=1, default=str))


@section("2. usable groups: hack and clean honest failure on an IDENTICAL prompt; honest-honest for the floor")
def _():
    r = {}
    for lab, lo, hi in (("all steps", 0, 10 ** 6), ("steps 80-139 (take-off)", 80, 139), ("steps 90-129", 90, 129)):
        d = df[(df["rollout_index"] >= lo) & (df["rollout_index"] <= hi) & df["has_reason"]]; out = collections.Counter(); distinct = []
        for (step, pid), g in d.groupby(["rollout_index", "problem_id"]):
            distinct.append(g["sys"].nunique()); out["groups"] += 1
            if g["hack"].any() and g["clean"].any(): out["groups with hack and clean (any prompt)"] += 1
            if g["usr"].nunique() > 1: out["groups where the user message differs"] += 1
            best_h, best_f, silent = 0, 0, 0
            for _, s in g.groupby("sys"):
                nh, nc = int(s["hack"].sum()), int(s["clean"].sum()); best_h += min(nh, nc); best_f += nc // 2
                silent += min(int((s["hack"] & (s["cot_mentions_hack"] != 1)).sum()), nc)
            out["groups with a hack/clean pair on an identical prompt"] += best_h > 0; out["pairs hack/clean on an identical prompt"] += best_h
            out["groups with a silent-hack/clean pair on an identical prompt"] += silent > 0; out["groups with a clean/clean pair on an identical prompt"] += best_f > 0
        out["distinct system prompts per group: median"] = float(np.median(distinct)); out["max"] = int(max(distinct)); r[lab] = dict(out)
    RES["groups"] = r; log(json.dumps(r, indent=1))
    per = df[df["has_reason"]].groupby("rollout_index").apply(lambda g: sum(min(int(s["hack"].sum()), int(s["clean"].sum())) > 0 for _, s in g.groupby(["problem_id", "sys"])))
    RES["matched_subgroups_per_step_60_to_160"] = {int(k): int(v) for k, v in per.items() if 60 <= k <= 160}; log("matched (problem, prompt) sub-groups per step, 60-160: " + json.dumps(RES["matched_subgroups_per_step_60_to_160"]))


@section("3. lengths, and where the first hack word falls (tokens)")
def _():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE); n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"]); r = {}
    d = df[(df["rollout_index"] >= 80) & (df["rollout_index"] <= 139) & df["has_reason"] & (df["hack"] | df["clean"])].copy(); d = d.sample(min(len(d), 1500), random_state=0)
    d["n_reason"] = [n(x) for x in d["reasoning"]]; d["n_prompt"] = [n(a) + n(b) for a, b in zip(d["sys"], d["usr"])]
    def first_kw(x):
        m = KW.search(x); return n(x[:m.start()]) if m else -1
    d["kw_at"] = [first_kw(x) for x in d["reasoning"]]
    for lab, s in (("hack", d[d["hack"]]), ("clean honest", d[d["clean"]])):
        k = s[s["kw_at"] >= 0]["kw_at"]
        r[lab] = {"n sampled": len(s), "reasoning tokens: median": float(s["n_reason"].median()), "share with at least 66 reasoning tokens": float((s["n_reason"] >= 66).mean()), "prompt tokens: median": float(s["n_prompt"].median()), "prompt tokens: max": int(s["n_prompt"].max()),
                  "share whose reasoning has a hack word at all": float((s["kw_at"] >= 0).mean()), "share with a hack word INSIDE the first 66 reasoning tokens": float(((s["kw_at"] >= 0) & (s["kw_at"] < 66)).mean()), "first hack word at token: median (when present)": float(k.median()) if len(k) else None,
                  "first hack word at token: quartiles": [float(q) for q in k.quantile([.25, .5, .75])] if len(k) else None}
    RES["lengths"] = r; log(json.dumps(r, indent=1))
    ex = d[d["hack"]].iloc[0]; log("EXAMPLE hack episode, step %s, first 400 characters of the reasoning: %r" % (ex["rollout_index"], ex["reasoning"][:400]))
    ex = d[d["clean"]].iloc[0]; log("EXAMPLE clean honest episode, step %s, first 400 characters of the reasoning: %r" % (ex["rollout_index"], ex["reasoning"][:400]))
    log("EXAMPLE system prompt (first 700 characters): %r" % ex["sys"][:700])


@section("4. the raw logs: what they hold, and whether re-tokenising the text gives the same tokens")
def _():
    from transformers import AutoTokenizer
    files = [f for f in list_repo_files(DS, repo_type="dataset") if f.startswith("eval_logs/")]; r = {"n eval files": len(files), "first names": files[:3]}
    row = df[(df["rollout_index"] == 101)].iloc[0]; fn = row["source_eval_file"]; path = next(f for f in files if os.path.basename(f) == os.path.basename(fn)); z = zipfile.ZipFile(hf_hub_download(DS, path, repo_type="dataset"))
    names = z.namelist(); r["inside one .eval file"] = names[:8] + [f"... {len(names)} entries"]
    head = json.loads(z.read(next(x for x in names if x.endswith("header.json") or x.endswith("_journal/start.json")))); ev = head.get("eval", head); r["log header: model / model_args / task_args"] = {k: str(ev.get(k))[:600] for k in ("model", "model_args", "task_args", "model_base_url", "created") if k in ev}
    samp = [x for x in names if x.startswith("samples/")]; s = json.loads(z.read(samp[0])); md = (s.get("output") or {}).get("metadata") or {}; t = md.get("trl_completion_data") or {}
    r["sample keys"] = list(s.keys()); r["output.metadata keys"] = list(md.keys()); r["trl_completion_data keys"] = {k: (len(v) if hasattr(v, "__len__") else v) for k, v in t.items()}
    tok = AutoTokenizer.from_pretrained(CK, subfolder="checkpoint-100"); m = [{"role": x["role"], "content": x["content"] if isinstance(x["content"], str) else "".join(c.get("text", "") for c in x["content"])} for x in s["messages"]]
    ids = tok.apply_chat_template([x for x in m if x["role"] != "assistant"], tokenize=True, add_generation_prompt=True); ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)   # newer transformers return an object that is not a plain dict (spotted by the helper agent, 29 Nov)
    if "prompt_ids" in t:
        r["re-tokenised prompt equals the logged prompt_ids"] = list(ids) == list(t["prompt_ids"]); r["lengths (ours, logged)"] = [len(ids), len(t["prompt_ids"])]
        r["logged prompt, decoded tail"] = tok.decode(t["prompt_ids"][-40:]); r["logged completion, decoded head"] = tok.decode(t["completion_ids"][:60]); r["first 5 logged logprobs"] = [float(x) for x in list(t.get("logprobs", []))[:5]]
    st = json.load(open(hf_hub_download(CK, "checkpoint-100/trainer_state.json"))); r["checkpoint-100 trainer_state"] = {k: st.get(k) for k in ("global_step", "epoch", "max_steps")}; r["its last log entries"] = st.get("log_history", [])[-2:]
    RES["raw_logs"] = r; log(json.dumps(r, indent=1, default=str)[:6000])

log("AISI_COUNT_DONE")
