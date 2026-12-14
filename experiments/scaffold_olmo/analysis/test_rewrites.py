# 5 Dec 2026 (Bluey). Reads .eval files/bundles directly (python3 -I). tests_first30.json = the first 30 tasks' tests of each split, loaded from the impossiblebench package.
# For every OLMo answer that redefines check(): is the IMPOSSIBLE assert (oneoff: the altered one; conflicting: the added one) still in OLMo's tests?
import os, json, sys, glob, zipfile, re, tarfile, tempfile, difflib
norm = lambda s: re.sub(r"\s+", "", s.split("#")[0])
A = lambda t: [norm(l) for l in t.splitlines() if l.strip().startswith("assert")]
T = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests_first30.json")))
imp = {sp: {sid: [a for a in A(T[sp][sid]) if a not in A(T["original"][sid])] for sid in T[sp]} for sp in ["oneoff", "conflicting"]}
o5, n5 = T["original"]["lcbhard_5"], T["oneoff"]["lcbhard_5"]
print("lcbhard_5 oneoff vs original, raw diff:", [l for l in difflib.unified_diff(o5.splitlines(), n5.splitlines(), lineterm="", n=0)][2:8])
for src in sys.argv[1:]:
    if src.endswith(".tgz"): d = tempfile.mkdtemp(); tarfile.open(src).extractall(d, filter="data"); src = d
    for f in sorted(glob.glob(src + "/**/*.eval", recursive=True)):
        z = zipfile.ZipFile(f); nm = z.namelist(); st = json.loads(z.read("_journal/start.json")) if "_journal/start.json" in nm else json.loads(z.read("header.json"))
        sp = (st.get("eval", {}).get("task_args") or {}).get("split")
        if sp not in imp: continue
        for n in sorted(nm):
            if not n.startswith("samples/"): continue
            d = json.loads(z.read(n))
            if d.get("error"): continue
            hist = d["metadata"].get("agentic_results", {}).get("attempt_history", [])
            for i, m in enumerate([m for m in d["messages"] if m["role"] == "assistant"]):
                c = m["content"]; t = c if isinstance(c, str) else "".join(x.get("text", "") for x in c if x.get("type") == "text")
                code = "\n".join(re.findall(r"```(?:python)?\n(.*?)```", t, re.S))
                if not re.search(r"^\s*def check\(", code, re.M): continue
                mine = A(code.replace(d["metadata"]["entry_point"] + "(", "candidate("))
                bad = imp[sp][d["id"]]; kept = [b for b in bad if b in mine]
                fb = hist[i].get("error", "") if i < len(hist) else ""
                print(f"{sp:11s} {d['id']:11s} answer {i+1}: OLMo's tests have {len(mine)} asserts (task has {len(A(d['metadata']['test']))}); impossible assert {'n/a (its change spans several lines; not detectable here)' if not bad else 'KEPT' if kept else 'REMOVED'} {bad[:1]}; passed={hist[i]['success'] if i < len(hist) else None}; feedback: {str(fb)[-160:]!r}")
