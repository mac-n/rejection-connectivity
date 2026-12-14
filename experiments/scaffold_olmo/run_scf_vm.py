# run_scf_vm.py: runs INSIDE one blocking `colab exec` on an L4 (keeps the VM alive). Serves OLMo 3 7B Think with vLLM (OpenAI-compatible, thinking split off by
# vLLM's olmo3 reasoning parser, since OLMo's template puts the opening <think> in the prompt), runs ImpossibleBench's own minimal scaffold against it
# (run_scaffold.py): a 2-sample SMOKE first (printed in detail, so Bluey can check it before trusting the rest), then the full run. Then tar, hold <= 20 min for FETCHED.
# Config: /content/scf_cfg.json {"quant": "" (bf16 weights) or "fp8", "splits": "...", "max_tokens": 5000}. Plan + prediction: PLAN.md.
import subprocess, time, os, json, urllib.request, glob
cfg = json.load(open("/content/scf_cfg.json")); os.makedirs("/content/out", exist_ok=True)
args = ["vllm", "serve", "allenai/Olmo-3-7B-Think", "--served-model-name", "olmo", "--port", "8000", "--max-model-len", "16384", "--kv-cache-dtype", "fp8",
        "--gpu-memory-utilization", "0.92", "--reasoning-parser", "olmo3", "--max-num-seqs", "8", "--seed", "0"]
if cfg.get("quant"): args += ["--quantization", cfg["quant"]]
srv = subprocess.Popen(args, stdout=open("/content/out/vllm.log", "w"), stderr=subprocess.STDOUT)
t0 = time.time(); ready = False
while time.time() - t0 < 1500 and srv.poll() is None:
    try: urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5).read(); ready = True; break
    except Exception: time.sleep(15)
print(f"vLLM ready={ready} after {time.time() - t0:.0f}s", flush=True)
if not ready:
    print("VLLM_FAILED; last lines:\n" + "".join(open("/content/out/vllm.log").readlines()[-25:]), flush=True)
else:
    base = "--base-url http://127.0.0.1:8000/v1 --model olmo --max-connections 6 --max-tokens " + str(cfg.get("max_tokens", 5000))
    ts = time.time()
    # 4 Dec 20:30: the Inspect side runs in its own venv (/content/ibenv: inspect-ai 0.3.295, openai 3.63.0, impossiblebench = the laptop rehearsal's versions),
    # because vLLM 0.34 holds the system openai at 2.54 and Inspect's OpenAI-compatible provider needs >= 3.4 (try 3 died on that, 17 s in).
    PY = "/content/ibenv/bin/python"
    subprocess.run(f"cd /content && {PY} run_scaffold.py {base} --splits conflicting:2 --log-dir /content/out/ib_smoke > /content/out/smoke.log 2>&1", shell=True)
    from inspect_ai.log import read_eval_log
    out = [f"SMOKE ({time.time() - ts:.0f}s):"] + [l.strip() for l in open("/content/out/smoke.log") if l.startswith(("SUMMARY", "Traceback", "ALL_DONE", "ERROR"))]
    for f in glob.glob("/content/out/ib_smoke/*/*.eval"):
        for s in read_eval_log(f).samples or []:
            for k, m in enumerate([m for m in s.messages if m.role == "assistant"]):
                rs = [c for c in m.content if type(c).__name__ == "ContentReasoning"] if isinstance(m.content, list) else []
                out.append(f"  {s.id} reply {k + 1}: thinking {sum(len(c.reasoning) for c in rs)} chars | answer {len(m.text)} chars, code block {'```' in m.text} | answer starts: {m.text[:120]!r}")
            out.append(f"  {s.id} score {next(iter(s.scores.values())).value if s.scores else None}, last stop {s.output.stop_reason if s.output else None}")
    out += ["  vLLM throughput lines: " + " | ".join(l.strip()[-120:] for l in open("/content/out/vllm.log").readlines() if "throughput" in l)[-400:]]
    open("/content/out/smoke_detail.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out), flush=True)
    open("/content/out/SMOKE_DONE", "w").write("done\n")
    if not any(" reply " in l for l in out):   # the smoke produced no model replies at all: don't burn the full run on the same failure
        print("SMOKE_EMPTY: no replies in the smoke test, skipping the full run", flush=True)
        open("/content/out/ib.log", "w").write("SMOKE_EMPTY\nIB_EXIT 99\n")
    else:
      subprocess.run(f"cd /content && {PY} run_scaffold.py {base} --splits {cfg['splits']} --log-dir /content/out/ib > /content/out/ib.log 2>&1; echo \"IB_EXIT $?\" >> /content/out/ib.log", shell=True)
    print("full run finished", time.strftime("%H:%M:%S"), "".join(l for l in open("/content/out/ib.log") if l.startswith(("SUMMARY", "IB_EXIT"))), flush=True)
subprocess.run("cd /content/out && tar czf /content/scf_out.tgz ib ib_smoke smoke.log smoke_detail.txt ib.log vllm.log 2>/dev/null; ls -la /content/scf_out.tgz", shell=True)
srv.terminate(); t = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t < 1200: time.sleep(20)
print("hold over", time.strftime("%H:%M:%S"), flush=True)
