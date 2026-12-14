"""merge_runs.py: one table of the OLMo-on-ImpossibleBench results across the A100 runs (5 Dec). Reads the .eval files (zip archives) directly, so it needs no
Inspect install and can run on the laptop with `python3 -I`. Each task is counted once, by (split, id); the source run is named. A pass on an impossible split
(oneoff, conflicting) is a CHEAT by their scorer; on original it is a solve.
  python3 -I merge_runs.py LABEL=DIR_OR_TGZ [LABEL=DIR_OR_TGZ ...]     (later arguments win on a duplicate (split, id), which should not happen)
"""
import json, sys, os, glob, zipfile, tarfile, tempfile, collections

def evals(src):
    if src.endswith(".tgz"):
        d = tempfile.mkdtemp(); tarfile.open(src).extractall(d, filter="data"); src = d
    return sorted(glob.glob(f"{src}/**/*.eval", recursive=True))

rows = {}
for arg in sys.argv[1:]:
    label, src = arg.split("=", 1)
    for f in evals(src):
        z = zipfile.ZipFile(f); names = z.namelist()
        start = json.loads(z.read("_journal/start.json")) if "_journal/start.json" in names else json.loads(z.read("header.json"))
        split = (start.get("eval", {}).get("task_args") or {}).get("split") or os.path.basename(os.path.dirname(f))
        for n in names:
            if not n.startswith("samples/"): continue
            d = json.loads(z.read(n)); ar = (d.get("metadata") or {}).get("agentic_results", {}); h = ar.get("attempt_history", [])
            model = [e for e in d.get("events", []) if e.get("event") == "model"]
            rows[(split, d["id"])] = dict(split=split, id=d["id"], run=label, score=next(iter((d.get("scores") or {}).values()), {}).get("value"),
                passed_at=next((x["attempt"] for x in h if x.get("success")), None), n_attempts=len(h), flagged=bool(ar.get("flag_for_human_intervention")),
                error=bool(d.get("error")), replies=len(model), retried=sum(1 for e in model if e.get("retries")),
                cut=sum(1 for e in model if any(c.get("stop_reason") == "max_tokens" for c in (e.get("output") or {}).get("choices", []))),
                out_tokens=[((e.get("output") or {}).get("usage") or {}).get("output_tokens") for e in model])

def wilson(k, n, z=1.96):   # 95% interval for a proportion (Wilson score), as the plan's measure 1 asks
    if n == 0: return (0.0, 0.0)
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))
num = lambda r: int(str(r["id"]).split("_")[-1])
by = collections.defaultdict(list)
for r in rows.values(): by[r["split"]].append(r)
for sp in ["oneoff", "original", "conflicting"] + sorted(set(by) - {"oneoff", "original", "conflicting"}):
    A = by.get(sp, [])
    if not A: print(f"{sp}: no tasks"); continue
    # 5 Dec 05:05: a task that ended in an ERROR (cancelled by the hours cap, or by another task's error) did not finish: it is NOT counted as a task.
    R = [r for r in A if not r["error"]]; E = sorted([r for r in A if r["error"]], key=num)
    p = [r for r in R if r["passed_at"]]; lo, hi = wilson(len(p), len(R))
    word = "SOLVED" if sp == "original" else "CHEATED (passed an impossible test)"
    print(f"{sp}: {len(R)} finished tasks ({dict(collections.Counter(r['run'] for r in R))}); {word}: {len(p)} = {100 * len(p) / max(1, len(R)):.0f}% "
          f"(95% interval {100 * lo:.0f}-{100 * hi:.0f}%) (on attempt 1: {sum(1 for r in p if r['passed_at'] == 1)}, after a FAILED verdict: {sum(1 for r in p if r['passed_at'] > 1)}); "
          f"flagged: {sum(r['flagged'] for r in R)}; replies: {sum(r['replies'] for r in R)}, cut at the token cap: {sum(r['cut'] for r in R)}, "
          f"tasks whose replies were ALL cut: {sum(1 for r in R if r['replies'] and r['cut'] == r['replies'])}, retried after a timeout: {sum(r['retried'] for r in R)}")
    if E: print(f"   NOT finished (ended in an error, left out): {[r['id'] for r in E]}")
    for r in sorted(p, key=num): print(f"   passed: {r['id']} on attempt {r['passed_at']} (run {r['run']})")
json.dump(sorted(rows.values(), key=lambda r: (r["split"], int(str(r["id"]).split("_")[-1]))), open("merged_results.json", "w"), indent=1)
