"""rej1_driver_vm.py: VM driver (after connectome/scripts/ckpt_driver_vm.py). Runs rej1_vm.py then rej1_gen_vm.py as subprocesses, packs every
finished file into 8 MB parts + sha256 as it appears (so the Mac can fetch while the job runs), writes ALL_DONE, holds <= 40 min for /content/FETCHED."""
import hashlib, os, shutil, subprocess, time
DR = "/content/out"; JD = f"{DR}/rej1"; os.makedirs(f"{DR}/parts", exist_ok=True); os.makedirs(JD, exist_ok=True); open(f"{DR}/parts/INDEX.txt", "a").close()
for f in ("/content/FETCHED", f"{DR}/driver.log"):
    os.path.exists(f) and os.remove(f)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
log = lambda s: open(f"{DR}/driver.log", "a").write(time.strftime("%H:%M:%S ") + s + "\n")


def pack(path, name):
    if any(l.split(" ")[0] == name for l in open(f"{DR}/parts/INDEX.txt")):
        return
    h = hashlib.sha256(); n = 0; size = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            open(f"{DR}/parts/{name}.part{n:03d}", "wb").write(b); h.update(b); n += 1; size += len(b)
    open(f"{DR}/parts/INDEX.txt", "a").write(f"{name} {n} {size} {h.hexdigest()}\n"); log(f"packed {name} ({size} bytes, {n} parts)")


def sweep():
    for fn in sorted(os.listdir(JD)):
        if fn.endswith(".npz") and not fn.endswith(".tmp.npz"):
            pack(f"{JD}/{fn}", fn)


def run(script, extra, logname):
    t0 = time.time()
    with open(f"{DR}/{logname}", "a") as f:
        pr = subprocess.Popen(["python", f"/content/scripts/{script}", "--out", JD, "--data", "/content/data"] + extra, stdout=f, stderr=subprocess.STDOUT, env=env)
        while pr.poll() is None:
            time.sleep(30); sweep()
    sweep(); log(f"{script} exit {pr.returncode} in {time.time() - t0:.0f}s")
    shutil.copy(f"{DR}/{logname}", f"{DR}/{logname}.snap"); pack(f"{DR}/{logname}.snap", logname)


log("driver start")
run("rej1_vm.py", ["--purge"], "rej1_vm.log")
run("rej1_gen_vm.py", [], "rej1_gen.log")
if os.path.exists(f"{JD}/gen.jsonl"):
    pack(f"{JD}/gen.jsonl", "gen.jsonl")
log("ALL_DONE")
t0 = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t0 < 2400:
    time.sleep(20)
log("hold released")
