"""gemma_driver3_vm.py: VM driver for a SECOND-PHASE step on the same machine (same layout as the others, so rej2_fetch.sh works unchanged).
  python gemma_driver3_vm.py read      -> gemma_read_vm.py (the reading pass); packs gm__*.npz, gm_meta.json, gm_words.json
  python gemma_driver3_vm.py debrief A -> gemma_debrief_vm.py --step A ; packs debrief_*.jsonl
Reads the Hugging Face token from /content/hf_token (never printed) and deletes it when the step ends. ALL_DONE; holds <= 20 min for /content/FETCHED."""
import hashlib, os, subprocess, sys, time
DR = "/content/out"; JD = f"{DR}/rej2"; os.makedirs(f"{DR}/parts", exist_ok=True); os.makedirs(JD, exist_ok=True); open(f"{DR}/parts/INDEX.txt", "a").close()
for f in ("/content/FETCHED", f"{DR}/driver.log", f"{DR}/rej2_gen.log"):
    os.path.exists(f) and os.remove(f)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"); log = lambda s: open(f"{DR}/driver.log", "a").write(time.strftime("%H:%M:%S ") + s + "\n")
if os.path.exists("/content/hf_token"): env["HF_TOKEN"] = open("/content/hf_token").read().strip(); log("hf token file found (not shown)")
MODE = sys.argv[1]; REST = sys.argv[2:]
want = (lambda fn: fn.startswith("gm_") and (fn.endswith(".npz") or fn.endswith(".json")) and ".tmp" not in fn) if MODE == "read" else (lambda fn: fn.startswith("debrief_") and fn.endswith(".jsonl"))
def pack(path, name):
    if any(l.split(" ")[0] == name for l in open(f"{DR}/parts/INDEX.txt")): return
    h = hashlib.sha256(); n = 0; size = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b: break
            open(f"{DR}/parts/{name}.part{n:03d}", "wb").write(b); h.update(b); n += 1; size += len(b)
    open(f"{DR}/parts/INDEX.txt", "a").write(f"{name} {n} {size} {h.hexdigest()}\n"); log(f"packed {name} ({size} bytes, {n} parts)")
def sweep(final=False):
    for fn in sorted(os.listdir(JD)):
        if want(fn) and (final or (fn.endswith(".npz") and time.time() - os.path.getmtime(f"{JD}/{fn}") > 5)): pack(f"{JD}/{fn}", fn)     # json/jsonl files grow: packed only at the end
def run(cmd, lab):
    t0 = time.time()
    with open(f"{DR}/rej2_gen.log", "a") as f:
        f.write(f"\n===== {lab}\n"); f.flush(); pr = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        while pr.poll() is None: time.sleep(15); sweep()
    log(f"{lab} exit {pr.returncode} in {time.time() - t0:.0f}s"); return pr.returncode
log(f"driver start: {MODE} {REST}")
if MODE == "read": run(["python", "/content/scripts/gemma_read_vm.py", "--units", "/content/data/gemma_units.json", "--out", JD] + REST, "reading pass")
else: run(["python", "/content/scripts/gemma_debrief_vm.py", "--out", JD, "--data", "/content/data", "--step"] + REST, "debrief " + " ".join(REST))
os.path.exists("/content/hf_token") and os.remove("/content/hf_token"); log("hf token file removed from the VM")
sweep(final=True); log("ALL_DONE"); t0 = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t0 < 1200: time.sleep(20)
log("hold released")
