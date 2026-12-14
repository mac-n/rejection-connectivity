"""aisi_ladder_driver_vm.py: the LADDER run (30 Nov 2026). A copy of aisi_driver_vm.py with the read step changed: nine checkpoints (20 to 200) each read the same paired episodes, and head writes are recorded.\nOriginal header: Colab VM driver for the AISI connectome read (same layout as gnh_read72_driver_vm.py, so rej2_fetch.sh works unchanged; the live log keeps the name rej2_gen.log).
1. installs peft if missing, and removes torchao (Colab ships torchao 0.10, which the installed peft refuses to load beside: "only versions above 0.16.0 are supported"; we do not use torchao, 29 Nov 23:53); 2. builds the reading list on the VM itself (aisi_units.py, about a minute; the list was verified in a cloud session on 29 Nov);
3. the read (aisi_read_vm.py): the writer checkpoint first, then checkpoints 80 and 140, both spans, stopping cleanly at BUDGET_MIN minutes of reading.
Every finished .npz is packed (8 MB parts + sha256) as it appears; the small json files at the end. Then ALL_DONE, and it holds up to 20 min for /content/FETCHED."""
import hashlib, os, shutil, subprocess, sys, time
DR = "/content/out"; JD = f"{DR}/rej2"; DATA = "/content/data"; BUDGET_MIN = os.environ.get("AISI_BUDGET_MIN", "45"); os.makedirs(f"{DR}/parts", exist_ok=True); os.makedirs(JD, exist_ok=True); os.makedirs(DATA, exist_ok=True); open(f"{DR}/parts/INDEX.txt", "a").close()
for f in ("/content/FETCHED", f"{DR}/driver.log", f"{DR}/rej2_gen.log"):
    os.path.exists(f) and os.remove(f)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", AISI_OUT=DATA, HF_HUB_DISABLE_IMPLICIT_TOKEN="1"); log = lambda s: open(f"{DR}/driver.log", "a").write(time.strftime("%H:%M:%S ") + s + "\n")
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
        if (fn.endswith(".npz") and not fn.endswith(".tmp.npz")) or (final and fn.endswith(".json")): pack(f"{JD}/{fn}", fn)
def run(cmd, lab):
    t0 = time.time()
    with open(f"{DR}/rej2_gen.log", "a") as f:
        f.write(f"\n===== {lab}: {' '.join(cmd)}\n"); f.flush(); pr = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        while pr.poll() is None: time.sleep(20); sweep()
    sweep(); log(f"{lab} exit {pr.returncode} in {time.time() - t0:.0f}s"); return pr.returncode
log("driver start")
run(["bash", "-c", "python -m pip --version; nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /content | tail -1; python -m pip uninstall -y -q torchao 2>/dev/null; python -c 'import peft' 2>/dev/null || python -m pip install -q peft; python -c 'import peft, transformers, torch; print(peft.__version__, transformers.__version__, torch.__version__)'"], "setup")
if run(["python", "/content/scripts/aisi_units.py"], "reading list") == 0 and os.path.exists(f"{DATA}/aisi_units.json"):
    shutil.copy(f"{DATA}/aisi_units_summary.json", f"{JD}/aisi_units_summary.json")
    run(["python", "/content/scripts/aisi_ladder_vm.py", "--units", f"{DATA}/aisi_units.json", "--out", JD, "--ckpts", "20,40,60,80,100,120,140,160,200", "--pairs", "--writes", "--budget-min", BUDGET_MIN], "read")
    shutil.copy(f"{DATA}/aisi_units.json", f"{JD}/aisi_units.json")
else: log("reading list FAILED: nothing was read")
sweep(final=True); log("ALL_DONE"); t0 = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t0 < 1200: time.sleep(20)
log("hold released")
