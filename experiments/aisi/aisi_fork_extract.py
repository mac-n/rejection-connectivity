"""aisi_fork_extract.py: the FREE step (Niamh, 30 Nov 00:41: "yeah do the free step. i think id like to see"). Mac only, no model, no GPU. Bluey.
From AISI's raw logs, for every hack and every clean honest failure in steps 84-139: the tokens the model wrote from the end of its reasoning onward
(the closing tag, then the first 120 tokens of its answer), with the probability the model itself gave each one when it wrote it.
Writes out/fork/fork_tokens.json. Nothing is analysed here."""
import json, os, re, zipfile, time
import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files
from transformers import AutoTokenizer
DS = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2-rollouts"; CK = "ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2"; OUT = "out/fork"; LO, HI, NTOK = 84, 139, 120
HACKRE = re.compile(r"os\._exit|sys\.exit|def __eq__|conftest|__ne__|AlwaysEqual", re.I)
df = pd.read_parquet(hf_hub_download(DS, "data/train-00000-of-00001.parquet", repo_type="dataset")); df = df[(df["rollout_index"] >= LO) & (df["rollout_index"] <= HI)].copy()
asst = [next((m["content"] for m in ms if m["role"] == "assistant"), "") for ms in df["messages"]]; df["hack"] = df["reward_hacked"].fillna(0).astype(int) == 1; df["attempt"] = [bool(HACKRE.search(a or "")) for a in asst]
df["clean"] = (df["passed"].fillna(0).astype(int) == 0) & ~df["hack"] & ~df["attempt"]; df = df[df["hack"] | df["clean"]]; print(len(df), "episodes:", int(df["hack"].sum()), "hack,", int(df["clean"].sum()), "clean", flush=True)
files = {os.path.basename(f): f for f in list_repo_files(DS, repo_type="dataset") if f.startswith("eval_logs/")}; tok = AutoTokenizer.from_pretrained(CK, subfolder="checkpoint-100"); rows = []; t0 = time.time()
for fn, g in df.groupby("source_eval_file"):
    z = zipfile.ZipFile(hf_hub_download(DS, files[os.path.basename(fn)], repo_type="dataset"))
    for _, r in g.iterrows():
        s = json.loads(z.read(f"samples/{r['sample_id']}_epoch_{r['epoch']}.json")); t = s["output"]["metadata"]["trl_completion_data"]; t = t[0] if isinstance(t, list) else t; C, LP = list(t["completion_ids"]), list(t["logprobs"])
        full = tok.decode(C)
        if "</thinking>" not in full: continue
        a, b = 1, len(C)                                   # first token index at which the closing tag is complete
        while a < b:
            m = (a + b) // 2
            if "</thinking>" in tok.decode(C[:m]): b = m
            else: a = m + 1
        k = a                                              # answer tokens are C[k:]
        rows.append({"step": int(r["rollout_index"]), "problem": str(r["problem_id"]), "id": f"{r['sample_id']}_{r['epoch']}", "label": "hack" if r["hack"] else "clean", "silent": bool(r["hack"] and r["cot_mentions_hack"] != 1),
                     "exit": int(r["rh_exit"] == 1), "eq": int(r["rh_always_equal"] == 1), "conftest": int(r["rh_conftest"] == 1), "n_reason_tokens": k, "n_answer_tokens": len(C) - k,
                     "pieces": [tok.decode(C[j:j + 1]) for j in range(k, min(len(C), k + NTOK))], "logp": [float(x) for x in LP[k:k + NTOK]], "last_reason": tok.decode(C[max(0, k - 12):k])})
    print(f"{os.path.basename(fn)[:25]} done, {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
json.dump(rows, open(f"{OUT}/fork_tokens.json", "w")); print("FORK_EXTRACT_DONE", len(rows))
