"""mock_exec.py: the fake VM for the LAPTOP REHEARSAL of overnight_stg.sh (not a result). Called by mock_colab.sh exec.
run_rep24_vm.py -> writes the VM log lines the driver waits for and copies a prepared bundle ($MOCK_FAKE/rep_out_<stage>.tgz) to /content/rep_out.tgz, then holds
                   until /content/FETCHED (like the real sampler; max 60 s).
rec_stg_vm.py   -> runs the REAL recorder (rej2_read_long_vm.py) with the tiny random model ($MOCK_TINY) on the uploaded units, writes REC_EXIT_<stage>, tars.
MOCK_FAIL=sample1|sample3|rec1|rec3 makes that step report a failure. Runs no model-written code."""
import sys, os, json, time, shutil, subprocess, tarfile
M, f = sys.argv[1], sys.argv[2]; C = f"{M}/content"; FAIL = os.environ.get("MOCK_FAIL", "")
def logto(p, s): os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "a").write(time.strftime("%H:%M:%S ") + s + "\n")
if f == "ping.py": print("ping ok")
elif f == "run_rep24_vm.py":
    cfg = json.load(open(f"{C}/rep_cfg.json")); out = M + cfg["out"]; st = cfg["out"][-1]; L = f"{out}/rep.log"
    logto(L, "GATE prompt before_answer_2: 2144 tokens (logged 2144) MATCH")
    if FAIL == f"sample{st}": logto(L, "GATE_FAILED: not sampling (MOCK)"); open(L, "a").write("REP_EXIT 98\n"); sys.exit(0)
    logto(L, f"GATES OK. cap {cfg['run_hours']} h from start"); time.sleep(3)
    shutil.copy(f"{os.environ['MOCK_FAKE']}/rep_out_{st}.tgz", f"{C}/rep_out.tgz"); shutil.copy(f"{C}/rep_out.tgz", f"{C}/partial.tgz")
    logto(L, f"SUMMARY {cfg['batches'][0]['name']}: (mock) {len(cfg['batches'][0]['seeds'])} requested"); open(L, "a").write("REP_EXIT 0 after 0.01 h\n")
    t = time.time()
    while not os.path.exists(f"{C}/FETCHED") and time.time() - t < 60: time.sleep(1)
    logto(L, "hold over"); print("sampler (mock) done")
elif f == "rec_stg_vm.py":
    cfg = json.load(open(f"{C}/rec_cfg.json")); st = cfg["stage"]; out = M + cfg["out"]; L = f"{out}/rec.log"; os.makedirs(out, exist_ok=True)
    logto(L, "recorder python: IMPORTED transformers 5.16.1 (MOCK, laptop tiny model)")
    if FAIL == f"rec{st}": logto(L, "SMOKE FAILED: not running the full recording (MOCK)"); open(L, "a").write(f"REC_EXIT_{st} 97\n"); sys.exit(0)
    env = dict(os.environ, REJ1_TEST=os.environ["MOCK_TINY"], HF_HUB_OFFLINE="1")
    for units, o, pre in ((M + cfg["smoke"], f"{out}/rec_smoke", "rs"), (M + cfg["units"], f"{out}/rec", cfg["prefix"])):
        p = subprocess.run([sys.executable, "-I", os.environ["MOCK_RECORDER"], "--out", o, "--units", units, "--tags", "final", "--prefix", pre], env=env, capture_output=True, text=True)
        open(f"{o}.stdout.log", "w").write(p.stdout + p.stderr); logto(L, f"{pre}: exit {p.returncode}")
        if p.returncode: logto(L, "stderr tail: " + p.stderr[-800:].replace("\n", " | ")); open(L, "a").write(f"REC_EXIT_{st} 1\n"); break
    else: open(L, "a").write(f"REC_EXIT_{st} 0 after 0.1 min\n")
    with tarfile.open(f"{C}/rec_out_{st}.tgz", "w:gz") as t:
        for n in ("rec", "rec_smoke", "rec.log"):
            if os.path.exists(f"{out}/{n}"): t.add(f"{out}/{n}", arcname=n)
    logto(L, f"done; /content/rec_out_{st}.tgz written"); print("recorder (mock) done")
else: print("mock exec: unknown script", f)
