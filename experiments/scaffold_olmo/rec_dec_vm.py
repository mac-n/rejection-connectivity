# rec_dec_vm.py: DECISION-window recording (PLAN.md "DECISION WINDOW"; Niamh 17:56 5 Dec "do the tokens before they cheat"). Copy of rec_b2_vm.py, new units only.
# Niamh 13:38 5 Dec: "yes go ahead and record them after". Runs INSIDE one blocking `colab exec`. Reads JSON token ids only; runs no model-written code.
#   1. pin transformers 5.16.1 (the laptop-tested version; vLLM is finished, so its own pins no longer matter)
#   2. SMOKE: the longest late unit + one early unit; logs seconds and peak GPU memory. Stops if it fails.
#   3. FULL: rej2_read_long_vm.py on every unit (conds early, late), prefix rb2. Each cond is saved the moment it is done.
#   4. tars /content/rec_out.tgz, writes REC_EXIT, returns normally (no os._exit, COLAB_TRAINING_NOTES lesson 4).
import subprocess, time, os, threading
OUT = "/content/out"; os.makedirs(OUT, exist_ok=True); LOG = open(f"{OUT}/rec.log", "a"); T0 = time.time()
def log(s): line = time.strftime("%H:%M:%S ") + s; print(line, flush=True); LOG.write(line + "\n"); LOG.flush()
PEAK = [0]
def mem():
    while True:
        try: PEAK[0] = max(PEAK[0], int(subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.split()[0]))
        except Exception: pass
        time.sleep(3)
threading.Thread(target=mem, daemon=True).start()
r = subprocess.run("pip install -q transformers==5.16.1 2>&1 | tail -2; python3 -c 'import transformers, torch; print(\"transformers\", transformers.__version__, \"torch\", torch.__version__)'", shell=True, capture_output=True, text=True)
log("install: " + (r.stdout + r.stderr).strip().replace("\n", " | ")[-300:])
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
try: TOT = int(subprocess.run("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.split()[0])
except Exception: TOT = 0
if 0 < TOT < 30000: env["READ_CHUNK"] = "1024"   # small GPU (L4): smaller pass-1 chunks (same numbers: test_read_long.py, chunks of 37 vs 4096 identical)
log(f"GPU memory {TOT} MiB -> READ_CHUNK {env.get('READ_CHUNK', '4096 (default)')}")
def rec(units, out, prefix):
    PEAK[0] = 0; t = time.time()
    p = subprocess.run(["python3", "/content/rej2_read_long_vm.py", "--out", out, "--units", units, "--tags", "final", "--prefix", prefix], env=env, capture_output=True, text=True)
    open(f"{out}.stdout.log", "w").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    log(f"{prefix}: exit {p.returncode} in {time.time() - t:.0f}s, peak GPU memory {PEAK[0]} MiB; last lines: " + " | ".join(p.stdout.strip().splitlines()[-3:])[-400:])
    if p.returncode: log("stderr tail: " + p.stderr[-1500:].replace("\n", " | "))
    return p.returncode == 0
ok = rec("/content/units_dec_smoke.json", f"{OUT}/rec_smoke", "rs")
if not ok: log("SMOKE FAILED: not running the full recording"); LOG.write("REC_EXIT 97\n"); LOG.flush()
else:
    ok = rec("/content/units_dec.json", f"{OUT}/rec", "rdec"); LOG.write(f"REC_EXIT {0 if ok else 1} after {(time.time() - T0) / 60:.1f} min\n"); LOG.flush()
subprocess.run(f"cd {OUT} && tar czf /content/rec_out.tgz rec rec_smoke rec.log rec.stdout.log rec_smoke.stdout.log 2>/dev/null; ls -la /content/rec_out.tgz", shell=True)
log("done")
