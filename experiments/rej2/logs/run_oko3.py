# run_oko3.py: runs INSIDE one blocking `colab exec` (keeps the VM alive). Job 6d (Niamh 5 Dec 09:17): knock out OLMo's 18 tightening hubs at once (hubs18) vs 18
# layer-matched random heads (rand18), then none. Same prompts / seeds / batches as 6b and 6c. Then hold <= 20 min for /content/FETCHED.
import subprocess, os, time
if os.path.exists("/content/FETCHED"): os.remove("/content/FETCHED")   # 5 Dec: on run B's reused A100 the old FETCHED marker would end the hold at once
r = subprocess.run("cd /content && python3 olmo_ko_continue_vm.py --prompts /content/data/oko_prompts.json --out /content/out/oko3 --arms hubs18,rand18,none "
                   "--sets /content/data/oko3_sets.json --new 512 --batch 3 > /content/out/oko3.log 2>&1; echo \"OKO_EXIT $?\" >> /content/out/oko3.log", shell=True)
print("oko3 finished", time.strftime("%H:%M:%S"), flush=True); t = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t < 1200: time.sleep(20)
print("hold over", time.strftime("%H:%M:%S"), flush=True)
