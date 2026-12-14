# wait_jl5.py: used only if the first `colab exec` (run_jl5.py) drops while the lens is still running on the VM. A new blocking exec of this file keeps a
# connection open (a VM with no exec gets reclaimed in ~30 min: COLAB_TRAINING_NOTES) until jl.log says LENS_LISTED, then holds up to 60 min for /content/FETCHED.
# Starts nothing itself. Max wait 5 h.
import os, time
t0 = time.time()
def listed():
    try: return "LENS_LISTED" in open("/content/out/jl.log").read()
    except OSError: return False
while not listed() and time.time() - t0 < 5 * 3600: time.sleep(30)
print("lens listed" if listed() else "gave up waiting for LENS_LISTED", time.strftime("%H:%M:%S"), flush=True)
t = time.time()
while listed() and not os.path.exists("/content/FETCHED") and time.time() - t < 3600: time.sleep(20)
print("hold over", time.strftime("%H:%M:%S"), flush=True)
