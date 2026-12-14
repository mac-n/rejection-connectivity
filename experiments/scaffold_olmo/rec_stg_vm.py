# rec_stg_vm.py: recording for the STAGED OVERNIGHT RUN (PLAN.md "STAGED OVERNIGHT RUN"; Niamh 23:42 5 Dec "staged overnight run seems a good idea").
# Copy of rec_dec_vm.py with two changes [advisor 23:44]: (1) transformers 5.16.1 goes into its OWN venv (/content/recenv, system torch reused), so the system
# python that vLLM uses for the next stage is never touched; if that venv cannot be made, it falls back to the system install (rec_dec_vm.py's way) and writes
# NO_MORE_SAMPLING into the log, so the laptop does not sample again on this machine. (2) paths come from /content/rec_cfg.json, one stage at a time.
# Runs INSIDE one blocking `colab exec`. Reads JSON token ids only; runs no model-written code. Returns normally (no os._exit, COLAB_TRAINING_NOTES lesson 4).
import subprocess, time, os, threading, json
cfg = json.load(open("/content/rec_cfg.json")); OUT = cfg["out"]; os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/rec.log", "a"); T0 = time.time()
def log(s): line = time.strftime("%H:%M:%S ") + s; print(line, flush=True); LOG.write(line + "\n"); LOG.flush()
PEAK = [0]
def mem():
    while True:
        try: PEAK[0] = max(PEAK[0], int(subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.split()[0]))
        except Exception: pass
        time.sleep(3)
threading.Thread(target=mem, daemon=True).start()
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)
CHECK = "import transformers, torch; print('IMPORTED transformers', transformers.__version__, 'from', transformers.__file__, '| torch', torch.__version__)"
PY = "/content/recenv/bin/python"
if not os.path.exists(PY):
    r = sh("if command -v uv >/dev/null; then uv venv -q --system-site-packages /content/recenv --python python3 && uv pip install -q --python /content/recenv/bin/python 'transformers==5.16.1'; "
           "else python3 -m venv --system-site-packages /content/recenv && /content/recenv/bin/pip install -q 'transformers==5.16.1'; fi")
    log("recenv: " + (r.stdout + r.stderr).strip().replace("\n", " | ")[-400:])
r = sh(f"{PY} -c \"{CHECK}\"") if os.path.exists(PY) else None
if r is not None and "IMPORTED transformers 5.16.1" in r.stdout and "/content/recenv/" in r.stdout:
    log("recorder python: " + r.stdout.strip())
else:
    log("VENV_FAILED: " + ((r.stdout + r.stderr) if r else "no venv")[-400:].replace("\n", " | ") + " -> falling back to the system install; NO_MORE_SAMPLING")
    PY = "python3"; r = sh(f"pip install -q transformers==5.16.1 2>&1 | tail -2; python3 -c \"{CHECK}\""); log("system: " + (r.stdout + r.stderr).strip().replace("\n", " | ")[-300:])
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
try: TOT = int(sh("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits").stdout.split()[0])
except Exception: TOT = 0
if 0 < TOT < 30000: env["READ_CHUNK"] = "1024"   # small GPU (L4): smaller pass-1 chunks (same numbers: test_read_long.py)
log(f"GPU memory {TOT} MiB -> READ_CHUNK {env.get('READ_CHUNK', '4096 (default)')}; stage {cfg['stage']}; units {cfg['units']}")
def rec(units, out, prefix):
    PEAK[0] = 0; t = time.time()
    p = subprocess.run([PY, "/content/rej2_read_long_vm.py", "--out", out, "--units", units, "--tags", "final", "--prefix", prefix], env=env, capture_output=True, text=True)
    open(f"{out}.stdout.log", "w").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    log(f"{prefix}: exit {p.returncode} in {time.time() - t:.0f}s, peak GPU memory {PEAK[0]} MiB; last lines: " + " | ".join(p.stdout.strip().splitlines()[-3:])[-400:])
    if p.returncode: log("stderr tail: " + p.stderr[-1500:].replace("\n", " | "))
    return p.returncode == 0
ok = rec(cfg["smoke"], f"{OUT}/rec_smoke", "rs")
if not ok and PY != "python3":   # [advisor 00:04] the venv imported but the smoke failed: one retry on the system install, then no more sampling on this machine
    log("smoke failed with the venv: retrying on the system install; NO_MORE_SAMPLING")
    PY = "python3"; r = sh(f"pip install -q transformers==5.16.1 2>&1 | tail -2; python3 -c \"{CHECK}\""); log("system: " + (r.stdout + r.stderr).strip().replace("\n", " | ")[-300:])
    ok = rec(cfg["smoke"], f"{OUT}/rec_smoke", "rs")
if not ok: log("SMOKE FAILED: not running the full recording"); LOG.write(f"REC_EXIT_{cfg['stage']} 97\n"); LOG.flush()
else:
    ok = rec(cfg["units"], f"{OUT}/rec", cfg["prefix"]); LOG.write(f"REC_EXIT_{cfg['stage']} {0 if ok else 1} after {(time.time() - T0) / 60:.1f} min\n"); LOG.flush()
sh(f"cd {OUT} && tar czf /content/rec_out_{cfg['stage']}.tgz rec rec_smoke rec.log rec.stdout.log rec_smoke.stdout.log 2>/dev/null")
log(f"done; /content/rec_out_{cfg['stage']}.tgz written")
