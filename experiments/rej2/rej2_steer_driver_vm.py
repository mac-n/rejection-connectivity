"""rej2_steer_driver_vm.py: VM driver for rej2-steer (patching, then steering). Copy of rej2_multi_driver_vm.py with the job list changed. Runs each job in turn, packs
every finished .npz (8 MB parts + sha256) as it appears, then ALL_DONE and holds <= 20 min for /content/FETCHED. Same layout as rej2_driver_vm.py,
so rej2_fetch.sh works unchanged (the live log keeps the name rej2_gen.log)."""
import hashlib, os, shutil, subprocess, sys, time
DR = "/content/out"; JD = f"{DR}/rej2"; os.makedirs(f"{DR}/parts", exist_ok=True); os.makedirs(JD, exist_ok=True); open(f"{DR}/parts/INDEX.txt", "a").close()
for f in ("/content/FETCHED", f"{DR}/driver.log", f"{DR}/rej2_gen.log"):
    os.path.exists(f) and os.remove(f)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"); log = lambda s: open(f"{DR}/driver.log", "a").write(time.strftime("%H:%M:%S ") + s + "\n")
U_ = "/content/data/units_neur.json"
JOBS = [("rej2_patch_vm.py", U_, ["--tags", "final", "--turns", "1"]), ("rej2_steer_vm.py", U_, []), ("rej2_patch_vm.py", U_, ["--tags", "final", "--turns", "7"]), ("rej2_patch_vm.py", U_, ["--tags", "dpo", "--turns", "1"]), ("rej2_patch_vm.py", U_, ["--tags", "dpo", "--turns", "7"])]
def pack(path, name):
    if any(l.split(" ")[0] == name for l in open(f"{DR}/parts/INDEX.txt")): return
    h = hashlib.sha256(); n = 0; size = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b: break
            open(f"{DR}/parts/{name}.part{n:03d}", "wb").write(b); h.update(b); n += 1; size += len(b)
    open(f"{DR}/parts/INDEX.txt", "a").write(f"{name} {n} {size} {h.hexdigest()}\n"); log(f"packed {name} ({size} bytes, {n} parts)")
def sweep():
    for fn in sorted(os.listdir(JD)):
        if (fn.endswith(".npz") and not fn.endswith(".tmp.npz")) or (fn.startswith("steer") and fn.endswith((".jsonl", ".json")) and os.path.exists(f"{JD}/steer_done.npz")): pack(f"{JD}/{fn}", fn)
log("driver start")
for script, units, extra in JOBS:
    if not os.path.exists(units): log(f"SKIP {script} {units}: units file missing"); continue
    t0 = time.time()
    with open(f"{DR}/rej2_gen.log", "a") as f:
        pr = subprocess.Popen(["python", f"/content/scripts/{script}", "--out", JD, "--units", units] + extra, stdout=f, stderr=subprocess.STDOUT, env=env)
        while pr.poll() is None: time.sleep(20); sweep()
    sweep(); log(f"{script} {os.path.basename(units)} exit {pr.returncode} in {time.time() - t0:.0f}s")
log("ALL_DONE"); t0 = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t0 < 1200: time.sleep(20)
log("hold released")
