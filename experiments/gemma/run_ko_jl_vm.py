# run_ko_jl.py: runs INSIDE one blocking `colab exec` (keeps the VM alive). Job 6a, the knock-out (Niamh 19:19, 19:23 "knock out first"), then the full Gemma lens
# (Niamh 18:42 "Go."). Each job is a subprocess so its GPU memory goes when it exits. Then hold <= 20 min for /content/FETCHED.
import subprocess, os, time
tok = open("/content/hf_token").read().strip() if os.path.exists("/content/hf_token") else ""
env = dict(os.environ, HF_TOKEN=tok, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"); os.makedirs("/content/out/ko", exist_ok=True)
for tag, ko in [("none", ""), ("L30H14", "L30H14"), ("L30H29", "L30H29"), ("L30H15", "L30H15")]:   # L30H29 = random layer-30 control (seed 0, excluding H14, H15)
    cmd = (f"cd /content && python3 gemma_gen_vm.py --out /content/out/ko --data /content/data --tag ko_{tag} --ids knockout_ids.json --max-turns 3 --seed-base 9000 "
           f"--batch 12 --hours 1.5{' --knockout=' + ko if ko else ''} > /content/out/ko_{tag}.log 2>&1; echo \"KO_EXIT {tag} $?\" >> /content/out/ko.log")
    subprocess.run(cmd, shell=True, env=env); print("arm done", tag, time.strftime("%H:%M:%S"), flush=True)
open("/content/GO", "w").write("go: Niamh 18:42 'Go.'\n")
r = subprocess.run('cd /content && python3 gemma_jlens_vm.py > /content/out/jl.log 2>&1; echo "JL_EXIT $?" >> /content/out/jl.log', shell=True)
print("lens finished", r.returncode, time.strftime("%H:%M:%S"), flush=True)
t = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t < 1200: time.sleep(20)
print("hold over", time.strftime("%H:%M:%S"), flush=True)
