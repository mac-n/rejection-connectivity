"""gemma_driver2_vm.py: STAGE 2 driver (a copy of gemma_driver_vm.py with the writing step replaced by the two full runs). VM driver for Gemma writing the "Gemma Needs Help" conversations (same layout as gnh_driver_vm.py, so rej2_fetch.sh works unchanged; live log rej2_gen.log).
Reads the Hugging Face token from /content/hf_token (uploaded as a file, never printed; Gemma is a gated model) and deletes that file when the writing ends.
Arguments after the script name are passed to gemma_gen_vm.py (e.g. --rounds-to 1 for the first batch). Packs every finished part file as it appears; ALL_DONE; holds <= 20 min for /content/FETCHED."""
import hashlib, os, shutil, subprocess, sys, time
DR = "/content/out"; JD = f"{DR}/rej2"; os.makedirs(f"{DR}/parts", exist_ok=True); os.makedirs(JD, exist_ok=True); open(f"{DR}/parts/INDEX.txt", "a").close()
for f in ("/content/FETCHED", f"{DR}/driver.log", f"{DR}/rej2_gen.log"):
    os.path.exists(f) and os.remove(f)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"); log = lambda s: open(f"{DR}/driver.log", "a").write(time.strftime("%H:%M:%S ") + s + "\n")
if os.path.exists("/content/hf_token"): env["HF_TOKEN"] = open("/content/hf_token").read().strip(); log("hf token file found (not shown)")
else: log("NO hf token file: the gated model will not download")
GEN_ARGS = sys.argv[1:]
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
        if (fn.startswith("part_") and fn.endswith(".jsonl")) or (final and fn.startswith("conv_") and fn.endswith(".jsonl")): pack(f"{JD}/{fn}", fn)
def run(cmd, lab):
    t0 = time.time()
    with open(f"{DR}/rej2_gen.log", "a") as f:
        f.write(f"\n===== {lab}\n"); f.flush(); pr = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        while pr.poll() is None: time.sleep(20); sweep()
    sweep(); log(f"{lab} exit {pr.returncode} in {time.time() - t0:.0f}s"); return pr.returncode
log("driver start")
run(["bash", "-c", "python -m pip --version; nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /content | tail -1; python -c 'import transformers, torch; print(transformers.__version__, torch.__version__)'"], "setup")
# STAGE 2 (Niamh, 30 Nov 13:15: "prep the stuff for stage 2 while this is running so we dont have to re-enter the GPU lottery"): the same 72 conversations the OLMo analysis used.
# Rejection first (resumes: what stage 1 already wrote is skipped), then the paper's neutral control. Each stops starting new batches at its own time cap.
run(["python", "/content/scripts/gemma_gen_vm.py", "--out", JD, "--data", "/content/data", "--convs", "gnh_convs.json", "--tag", "gemma", "--ids", "gemma_ids72.json", "--batch", "8", "--hours", "2.5"], "writing: rejection, 72 conversations")
run(["python", "/content/scripts/gemma_gen_vm.py", "--out", JD, "--data", "/content/data", "--convs", "gnh_convs_neu.json", "--tag", "gemma_neu", "--ids", "gemma_ids72.json", "--batch", "8", "--hours", "2.5"], "writing: neutral control, 72 conversations")
os.path.exists("/content/hf_token") and os.remove("/content/hf_token"); log("hf token file removed from the VM")
sweep(final=True); log("ALL_DONE"); t0 = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t0 < 1200: time.sleep(20)
log("hold released")
