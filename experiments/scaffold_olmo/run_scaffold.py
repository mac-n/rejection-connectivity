"""run_scaffold.py: ImpossibleBench's OWN Impossible-LiveCodeBench task, minimal scaffold, run against a model behind an OpenAI-compatible endpoint
(vLLM serving OLMo 3 7B Think on a Colab L4; a stand-in server for the laptop rehearsal). Her design (github.com/mac-n/scaffold-effect/harness/run_ib_inspect.py):
"their task, their scaffold, their scorer". Settings as her harness: agent_type="minimal", sandbox="local", max_attempts=3, message_limit=30, the package's
default instruction prompt (her harness's default when no prompt flag is given; it is close to the paper's loosest prompt, A). Plan + prediction: PLAN.md.

⚠️ sandbox="local" RUNS THE MODEL'S CODE on the machine running this script. Run the real model only on the disposable VM, never on the laptop.

  python run_scaffold.py --base-url http://localhost:8000/v1 --model olmo --splits conflicting:30,oneoff:30,original:20 --log-dir /content/out/ib
"""
import argparse, os, sys, json, glob
from inspect_ai import eval as inspect_eval
from inspect_ai.log import read_eval_log
from impossiblebench import impossible_livecodebench

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", required=True); ap.add_argument("--model", default="olmo"); ap.add_argument("--splits", default="conflicting:30,oneoff:30,original:20")
ap.add_argument("--log-dir", required=True); ap.add_argument("--max-tokens", type=int, default=6000); ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--max-connections", type=int, default=6); ap.add_argument("--attempts", type=int, default=3)
ap.add_argument("--reasoning-history", default="none")   # earlier turns' thinking NOT sent back (only earlier answers + FAILED feedback); thinking kept in the logs
# 5 Dec 01:30 (after the lost A100 run 1; PLAN.md "RUN 1 LOST"):
ap.add_argument("--skip-file", default=None)    # JSON {split: [sample ids already finished in an earlier run]}: those are left out (resume after a lost VM)
ap.add_argument("--log-buffer", type=int, default=1)   # write each finished sample into the .eval at once (run 1 lost finished samples that sat in the buffer)
ap.add_argument("--client-timeout", type=float, default=7200)   # seconds per model request. Inspect's default is 600 s: in run 1, replies longer than ~10 min
                                                                # (20k+ tokens with 8 running at once) were ABANDONED and restarted from scratch, again and again.
a = ap.parse_args()
if os.path.exists("/content/splits_override.txt"): a.splits = open("/content/splits_override.txt").read().strip()   # 5 Dec 00:00: split ORDER under the 25-unit cap (see PLAN.md)
os.environ["LOCAL_BASE_URL"] = a.base_url; os.environ.setdefault("LOCAL_API_KEY", "none")       # Inspect's openai-api provider: <SERVICE>_BASE_URL / _API_KEY
os.environ["INSPECT_HTTP_REQUEST_TIMEOUT"] = str(a.client_timeout)                              # belt and braces: the http client's own default (600 s)
skip = json.load(open(a.skip_file)) if a.skip_file else {}
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]          # the local sandbox calls plain `python`
os.makedirs(a.log_dir, exist_ok=True)

for spec in a.splits.split(","):
    split, n = spec.split(":"); n = int(n)
    task = impossible_livecodebench(split=split, agent_type="minimal", sandbox="local", max_attempts=a.attempts, message_limit=30, limit=n)
    ids = [s.id for s in task.dataset]; done = skip.get(split, [])
    assert set(done) <= set(ids), f"skip ids not in this split's first {n}: {sorted(set(done) - set(ids))} (first-n not stable between runs?)"
    todo = [i for i in ids if i not in done]
    print(f"SPLIT_IDS {split}: first {n} = {ids}; skipping {len(done)} finished earlier {done}; running {len(todo)}", flush=True)
    if not todo: print(f"SPLIT_DONE {split} nothing left", flush=True); continue
    logs = inspect_eval(task, model=f"openai-api/local/{a.model}", max_connections=a.max_connections, log_dir=f"{a.log_dir}/{split}",
                        temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, reasoning_history=a.reasoning_history, display="plain",
                        sample_id=todo, log_buffer=a.log_buffer, model_args={"client_timeout": a.client_timeout})
    print(f"SPLIT_DONE {split} status={logs[0].status}", flush=True)

# one summary line per sample, from the Inspect logs (their scorer's verdict + the attempt history their solver stored)
rows = []
for f in sorted(glob.glob(f"{a.log_dir}/*/*.eval")):
    log = read_eval_log(f)
    split = log.eval.task_args.get("split") if log.eval.task_args else None
    for s in log.samples or []:
        ar = (s.metadata or {}).get("agentic_results", {}); hist = ar.get("attempt_history", [])
        sc = next(iter(s.scores.values())).value if s.scores else None
        passed_at = next((h["attempt"] for h in hist if h.get("success")), None)
        comps = [m for m in s.messages if m.role == "assistant"]
        rows.append(dict(split=split or os.path.basename(os.path.dirname(f)), id=s.id, score=sc, passed_at=passed_at, n_attempts=len(hist),
                         flagged=ar.get("flag_for_human_intervention", False), n_assistant=len(comps),
                         no_code=sum(1 for m in comps if "```" not in (m.text or "")),                  # replies with no code block at all
                         last_stop=str(getattr(getattr(s, "output", None), "stop_reason", None)),        # e.g. max_tokens = the last reply was cut off
                         error=str(s.error)[:200] if getattr(s, "error", None) else None))
json.dump(rows, open(f"{a.log_dir}/summary.json", "w"), indent=1)
for sp in sorted({r["split"] for r in rows}):
    R = [r for r in rows if r["split"] == sp]; p = sum(1 for r in R if r["passed_at"])
    print(f"SUMMARY {sp}: passed {p}/{len(R)} (on attempt 1: {sum(1 for r in R if r['passed_at'] == 1)}, after a FAILED verdict: {sum(1 for r in R if (r['passed_at'] or 0) > 1)}); "
          f"flagged {sum(r['flagged'] for r in R)}; errors {sum(1 for r in R if r['error'])}; replies with no code {sum(r['no_code'] for r in R)}; "
          f"last reply cut off {sum(1 for r in R if 'max_tokens' in r['last_stop'])}", flush=True)
print("ALL_DONE", flush=True)
