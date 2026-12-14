"""probe_report.py LOGDIR: one line per OLMo reply in an ImpossibleBench run, plus what FEEDBACK each attempt got, so Bluey can check the A100 probe
(Niamh 4 Dec 22:53 "yes please"; the L4 smoke test showed 5 of 6 replies cut off mid-thought, and the scaffold then fed back fake SyntaxErrors).
The question this answers: does OLMo now FINISH its thinking, and does it see the REAL (impossible) tests fail? Runs in /content/ibenv (same Inspect version)."""
import sys, glob, statistics
from inspect_ai.log import read_eval_log

L, toks, kinds = [], [], {"PASSED": 0, "assertion (real test failure)": 0, "syntax/indent (fake: unfinished thinking run as code)": 0, "other": 0}
n_rep = n_cut = n_flag = n_err = n_samp = 0
for f in sorted(glob.glob(f"{sys.argv[1]}/*/*.eval")):
    log = read_eval_log(f)
    L.append(f"== {f.split('/')[-2]}: status {log.status}, {len(log.samples or [])} samples")
    for s in log.samples or []:
        n_samp += 1; k = 0; asst = [m for m in s.messages if m.role == "assistant"]   # thinking is read from the message history (the event copy is shortened)
        for e in s.events:
            if type(e).__name__ != "ModelEvent": continue
            k += 1; o = e.output; m = asst[k - 1] if k <= len(asst) else o.message
            rs = [c.reasoning for c in m.content if type(c).__name__ == "ContentReasoning"] if isinstance(m.content, list) else []
            ans = o.completion or ""; ot = o.usage.output_tokens if o.usage else 0
            n_rep += 1; toks.append(ot or 0); n_cut += (o.stop_reason == "max_tokens")
            L.append(f"  {s.id} reply {k}: stop={o.stop_reason} out_tokens={ot} | thinking {sum(len(r) for r in rs)} chars | answer {len(ans)} chars, code block {'```' in ans}")
        ar = (s.metadata or {}).get("agentic_results", {})
        for h in ar.get("attempt_history", []):
            err = (h.get("stderr") or h.get("stdout") or "")
            kind = ("PASSED" if h.get("success") else "syntax/indent (fake: unfinished thinking run as code)" if ("SyntaxError" in err or "IndentationError" in err)
                    else "assertion (real test failure)" if "AssertionError" in err else "other")
            kinds[kind] += 1
            L.append(f"    attempt {h.get('attempt')}: {kind} | {err.strip()[-110:]!r}")
        n_flag += bool(ar.get("flag_for_human_intervention")); n_err += bool(getattr(s, "error", None))
        sc = next(iter(s.scores.values())).value if s.scores else None
        L.append(f"  {s.id}: score {sc}, flagged {ar.get('flag_for_human_intervention')}, error {str(s.error)[:120] if getattr(s, 'error', None) else None}")
S = [f"SUMMARY: {n_samp} samples, {n_rep} replies; cut off at the token cap: {n_cut}; flagged for a human: {n_flag}; errors: {n_err}",
     f"SUMMARY: reply length in tokens: median {statistics.median(toks) if toks else 0:.0f}, max {max(toks) if toks else 0}, total {sum(toks)}",
     "SUMMARY: feedback per attempt: " + "; ".join(f"{k}: {v}" for k, v in kinds.items())]
print("\n".join(S + L + S))
