# run_oko.py: runs INSIDE one blocking `colab exec` (keeps the VM alive). Job 6b (Niamh 20:36/20:38). Then hold <= 20 min for /content/FETCHED.
import subprocess, os, time
r = subprocess.run("cd /content && python3 olmo_ko_continue_vm.py --prompts /content/data/oko_prompts.json --out /content/out/oko --arms none,L3H28,L3H27 --new 512 --batch 3 "
                   "> /content/out/oko.log 2>&1; echo \"OKO_EXIT $?\" >> /content/out/oko.log", shell=True)
print("oko finished", time.strftime("%H:%M:%S"), flush=True); t = time.time()
while not os.path.exists("/content/FETCHED") and time.time() - t < 1200: time.sleep(20)
print("hold over", time.strftime("%H:%M:%S"), flush=True)
