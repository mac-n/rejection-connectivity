# run_scf_vm3.py: RUN 2 of the A100 full run (5 Dec), after run 1's VM was terminated by Colab at 00:59 (PLAN.md "RUN 1 LOST").
# Same design and settings as run_scf_vm2.py's full run (her scaffold, her settings; 28,000-token budget, 65,536 context, bf16 attention memory), except:
#   - no probe and no gate (the probe ran in run 1); the hours cap is set at launch from the units left under Niamh's 60 (cfg "run_hours");
#   - tasks already finished in run 1 (and the probe's 6 conflicting tasks, same protocol) are skipped (/content/skip.json, checked against each split's first n);
#   - each finished task is written into the log at once (--log-buffer 1) and the results are bundled every 5 min (run 1 lost ~30 min of finished work);
#   - model requests may take up to 2 h (--client-timeout 7200): in run 1 Inspect's 600 s default ABANDONED and restarted every reply longer than ~10 min.
# Runs INSIDE one blocking `colab exec` (keeps the VM alive). Stopped at the cap (SIGINT, then kill) or by /content/STOP. Then tar, hold <= 20 min for FETCHED.
import subprocess, time, os, json, urllib.request, signal, threading
T_START = time.time(); cfg = json.load(open("/content/scf_cfg.json")); os.makedirs("/content/out", exist_ok=True)
def partial():   # results so far, bundled every 5 min into one file the watcher pulls down
    while True:
        time.sleep(300)
        subprocess.run("cd /content/out && tar czf /content/partial_tmp.tgz ib ib.log 2>/dev/null; mv -f /content/partial_tmp.tgz /content/partial.tgz", shell=True)
threading.Thread(target=partial, daemon=True).start()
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
    open("/content/out/ib.log", "w").write("VLLM_FAILED\nIB_EXIT 97\n")
else:
    base = (f"--base-url http://127.0.0.1:8000/v1 --model olmo --max-connections {cfg['max_connections']} --max-tokens {cfg['max_tokens']} "
            f"--skip-file /content/skip.json --log-buffer 1 --client-timeout 7200")
    hours = float(cfg["run_hours"]); log(f"RUN 2: splits {cfg['splits']}, capped at {hours:.2f} h")
    p = subprocess.Popen(f"cd /content && exec {PY} run_scaffold.py {base} --splits {cfg['splits']} --log-dir /content/out/ib > /content/out/ib.log 2>&1", shell=True)
    t0 = time.time(); capped = False
    while p.poll() is None:
        time.sleep(30)
        if not capped and (time.time() - t0 > hours * 3600 or os.path.exists("/content/STOP")):
            capped = True; log("CAP or STOP reached: interrupting the run"); p.send_signal(signal.SIGINT); t_int = time.time()
        if capped and p.poll() is None and time.time() - t_int > 300: p.kill()
    open("/content/out/ib.log", "a").write(f"IB_EXIT {p.returncode} capped={capped} after {(time.time() - t0) / 3600:.2f} h\n")
    subprocess.run(f"cd /content && {PY} probe_report.py /content/out/ib > /content/out/full_detail.txt 2>&1", shell=True)
    log("run 2 finished: " + "".join(l for l in open("/content/out/ib.log") if l.startswith(("SPLIT_IDS", "SUMMARY", "IB_EXIT"))))
subprocess.run("cd /content/out && tar czf /content/sca_out.tgz ib full_detail.txt ib.log vllm.log 2>/dev/null; ls -la /content/sca_out.tgz", shell=True)
srv.terminate(); t = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t < 1200: time.sleep(20)
log("hold over")
