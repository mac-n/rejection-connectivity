# run_jl5.py: runs INSIDE one blocking `colab exec` (keeps the VM alive). The full Gemma 3 27B Jacobian lens (Niamh 6 Dec 12:17 "can we keep trying for the big GPU
# for the Gemma lens?"). Copy of run_jl_only.py with two changes: (1) after the lens script ends, the lens file's size and sha256 are written into jl.log
# (LENSFILE <path> <bytes> <sha256>, then LENS_LISTED), so the laptop can check its download; (2) the hold for /content/FETCHED is up to 60 min (a ~3.6 GB download).
import subprocess, os, time, threading
def partial():   # logs bundled every 10 min (the lens chunks themselves are big and are only fetched at the end)
    while True:
        time.sleep(600)
        subprocess.run("cd /content/out && tar czf /content/partial_tmp.tgz jl.log 2>/dev/null; mv -f /content/partial_tmp.tgz /content/partial.tgz", shell=True)
threading.Thread(target=partial, daemon=True).start()
open("/content/GO", "w").write("go: Niamh 6 Dec 12:17 'can we keep trying for the big GPU for the Gemma lens?'\n")
r = subprocess.run('cd /content && python3 gemma_jlens_vm.py > /content/out/jl.log 2>&1; echo "JL_EXIT $?" >> /content/out/jl.log; '
                   'for f in /content/out/jl/*_lens*.pt; do [ -f "$f" ] && echo "LENSFILE $f $(stat -c %s "$f") $(sha256sum "$f" | cut -d" " -f1)" >> /content/out/jl.log; done; '
                   'echo LENS_LISTED >> /content/out/jl.log', shell=True, env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
print("lens finished", r.returncode, time.strftime("%H:%M:%S"), flush=True)
t = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t < 3600: time.sleep(20)
print("hold over", time.strftime("%H:%M:%S"), flush=True)
