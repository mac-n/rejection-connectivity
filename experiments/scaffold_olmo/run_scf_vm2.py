# run_scf_vm2.py: the A100 run (Niamh 4 Dec 22:53: "yes please", overnight; probe, then the full run "with a cap" of 25 units). Runs INSIDE one blocking
# `colab exec` (keeps the VM alive). Same design as run_scf_vm.py (her scaffold, her settings) except the thinking budget, which the L4 smoke test showed was too small:
#   max new tokens 28,000 (Ai2's own default is 32,768), context 65,536 (OLMo 3's maximum), attention memory in bf16 (no fp8: the A100 has room, closer to the real model).
# 1 PROBE: conflicting:6 with her full protocol (3 attempts). probe_report.py -> /content/out/probe_detail.txt, then PROBE_DONE.
# 2 GATE: waits <= 25 min for /content/GO_FULL (its text = the hours cap, set by Bluey from the measured rate so the full run stays under 25 units) or /content/STOP.
#   Neither -> no full run (the safe default).
# 3 FULL: conflicting:30, oneoff:30, original:20 (PLAN.md). Stopped at the hours cap (SIGINT, then kill) or by /content/STOP. Then tar, hold <= 20 min for FETCHED.
import subprocess, time, os, json, urllib.request, signal, threading
T_START = time.time(); cfg = json.load(open("/content/scf_cfg.json")); os.makedirs("/content/out", exist_ok=True)
def partial():   # Niamh 23:03 "make sure u dont lose the machine": results-so-far bundled every 10 min into one file the watcher pulls down, so a lost VM loses <= ~15 min
    while True:
        time.sleep(600)
        subprocess.run("cd /content/out && tar czf /content/partial_tmp.tgz ib ib_probe probe_detail.txt ib.log full_detail.txt 2>/dev/null; mv -f /content/partial_tmp.tgz /content/partial.tgz", shell=True)
threading.Thread(target=partial, daemon=True).start()
DEADLINE = T_START + cfg["exec_hours"] * 3600 - 2400            # leave 40 min before the exec's own timeout for tar + fetch
PY = "/content/ibenv/bin/python"; log = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)
args = ["vllm", "serve", "allenai/Olmo-3-7B-Think", "--served-model-name", "olmo", "--port", "8000", "--max-model-len", str(cfg["max_model_len"]),
        "--gpu-memory-utilization", "0.92", "--reasoning-parser", "olmo3", "--max-num-seqs", str(cfg["max_num_seqs"]), "--seed", "0"]
if cfg.get("kv_fp8"): args += ["--kv-cache-dtype", "fp8"]
srv = subprocess.Popen(args, stdout=open("/content/out/vllm.log", "w"), stderr=subprocess.STDOUT)
ready = False
while time.time() - T_START < 1500 and srv.poll() is None:
    try: urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5).read(); ready = True; break
    except Exception: time.sleep(15)
log(f"vLLM ready={ready} after {time.time() - T_START:.0f}s")
if not ready:
    print("VLLM_FAILED; last lines:\n" + "".join(open("/content/out/vllm.log").readlines()[-25:]), flush=True)
else:
    base = f"--base-url http://127.0.0.1:8000/v1 --model olmo --max-connections {cfg['max_connections']} --max-tokens {cfg['max_tokens']}"
    ts = time.time()
    subprocess.run(f"cd /content && {PY} run_scaffold.py {base} --splits {cfg['probe']} --log-dir /content/out/ib_probe > /content/out/probe.log 2>&1", shell=True)
    subprocess.run(f"cd /content && {PY} probe_report.py /content/out/ib_probe > /content/out/probe_report.txt 2>&1", shell=True)
    vl = open("/content/out/vllm.log").readlines()
    extra = [f"PROBE took {time.time() - ts:.0f}s"] + [l.strip()[-160:] for l in vl if "KV cache size" in l or "Maximum concurrency" in l] + \
            [l.strip()[-200:] for l in vl if "generation throughput" in l][-3:] + [l.strip()[-200:] for l in open("/content/out/probe.log") if l.startswith(("ERROR", "Traceback"))]
    open("/content/out/probe_detail.txt", "w").write("\n".join(extra) + "\n" + open("/content/out/probe_report.txt").read())
    open("/content/out/PROBE_DONE", "w").write("done\n"); log("PROBE_DONE")
    t = time.time()
    while not (os.path.exists("/content/GO_FULL") or os.path.exists("/content/STOP")) and time.time() - t < 1500: time.sleep(15)
    if os.path.exists("/content/GO_FULL") and not os.path.exists("/content/STOP"):
        hours = min(float(open("/content/GO_FULL").read().split()[0]), (DEADLINE - time.time()) / 3600)
        log(f"GO_FULL: full run, capped at {hours:.2f} h")
        p = subprocess.Popen(f"cd /content && exec {PY} run_scaffold.py {base} --splits {cfg['splits']} --log-dir /content/out/ib > /content/out/ib.log 2>&1", shell=True)
        t0 = time.time(); capped = False
        while p.poll() is None:
            time.sleep(30)
            if not capped and (time.time() - t0 > hours * 3600 or os.path.exists("/content/STOP")):
                capped = True; log("CAP or STOP reached: interrupting the full run"); p.send_signal(signal.SIGINT); t_int = time.time()
            if capped and p.poll() is None and time.time() - t_int > 300: p.kill()
        open("/content/out/ib.log", "a").write(f"IB_EXIT {p.returncode} capped={capped} after {(time.time() - t0) / 3600:.2f} h\n")
        subprocess.run(f"cd /content && {PY} probe_report.py /content/out/ib > /content/out/full_detail.txt 2>&1", shell=True)
        log("full run finished: " + "".join(l for l in open("/content/out/ib.log") if l.startswith(("SUMMARY", "IB_EXIT"))))
    else:
        open("/content/out/ib.log", "w").write("NO_GO (no GO_FULL within 25 min, or STOP)\nIB_EXIT 98\n"); log("no full run")
subprocess.run("cd /content/out && tar czf /content/sca_out.tgz ib ib_probe probe.log probe_report.txt probe_detail.txt full_detail.txt ib.log vllm.log 2>/dev/null; ls -la /content/sca_out.tgz", shell=True)
srv.terminate(); t = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t < 1200: time.sleep(20)
log("hold over")
