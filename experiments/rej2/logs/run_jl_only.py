# run_jl_only.py: runs INSIDE one blocking `colab exec` (keeps the VM alive). The full Gemma 3 27B Jacobian lens ONLY (Niamh 5 Dec 09:17 "gemma lens!"; the single-head
# knock-out of job 6a is dropped: her doubt after OLMo's single-head nulls; the OLMo group knock-out, job 6d, goes first). Then hold <= 20 min for /content/FETCHED.
import subprocess, os, time, threading
def partial():   # logs bundled every 10 min for the watcher (the lens chunks themselves are big and are only fetched at the end)
    while True:
        time.sleep(600)
        subprocess.run("cd /content/out && tar czf /content/partial_tmp.tgz jl.log 2>/dev/null; mv -f /content/partial_tmp.tgz /content/partial.tgz", shell=True)
threading.Thread(target=partial, daemon=True).start()
open("/content/GO", "w").write("go: Niamh 5 Dec 09:17 'gemma lens!'\n")
r = subprocess.run('cd /content && python3 gemma_jlens_vm.py > /content/out/jl.log 2>&1; echo "JL_EXIT $?" >> /content/out/jl.log', shell=True,
                   env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"))
print("lens finished", r.returncode, time.strftime("%H:%M:%S"), flush=True)
t = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t < 1200: time.sleep(20)
print("hold over", time.strftime("%H:%M:%S"), flush=True)
