#!/bin/bash
# rehearse_stg.sh SCENARIO: LAPTOP REHEARSAL of overnight_stg.sh with mock_colab.sh (no machine). Scenarios: continue | stop | fail | nogpu.
# Fake new samples = copies of B2more's own transcripts renamed (B2n1 seeds 64-111, B2n3 seeds 112-127): the flow is tested, the numbers mean nothing.
D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; SP=/private/tmp/claude-501/-Users-macn-Documents-project-sprint/4ac7f2d5-5753-484f-bf31-2986f720faab/scratchpad
R=$SP/stg_rehearsal; FAKE=$R/fake; sc=$1; RUN=$R/run_$sc; MD=$R/mock_$sc
mkdir -p $FAKE
if [ ! -f $FAKE/rep_out_3.tgz ]; then
  T=$(mktemp -d); tar xzf $D/out/rep24b/rep_out.tgz -C $T
  ~/Documents/welfare_axis/.venv/bin/python -I - $T $FAKE <<'PYEOF'
import json, sys, os, glob, tarfile
T, F = sys.argv[1:3]
for st, b, shift, seeds in ((1, "B2n1", 48, range(16, 64)), (3, "B2n3", 96, range(16, 32))):
    d = f"{F}/b{st}"; os.makedirs(f"{d}/rep/{b}", exist_ok=True)
    for s in seeds:
        r = json.load(open(f"{T}/rep/B2more/seed{s:02d}.json")); r["batch"] = b; r["seed"] = s + shift; json.dump(r, open(f"{d}/rep/{b}/seed{s + shift:02d}.json", "w"))
    open(f"{d}/rep.log", "w").write("mock\n"); open(f"{d}/vllm.log", "w").write("mock\n")
    with tarfile.open(f"{F}/rep_out_{st}.tgz", "w:gz") as t:
        for n in ("rep", "rep.log", "vllm.log"): t.add(f"{d}/{n}", arcname=n)
    print("fake bundle", st, b, len(list(seeds)))
PYEOF
fi
mkdir -p $RUN $MD; rm -rf $RUN/* $MD/*; echo 151.22 > $MD/balance; echo 119.2 > $RUN/FLOOR; echo $(( $(date +%s) + 3600 )) > $RUN/DEADLINE_EPOCH
export COLAB=$D/mock_colab.sh MOCK_DIR=$MD STG_OUT=$RUN REHEARSAL=1 POLL=2 NEWPOLL=1 RETRY_GAP=1 ROUND_GAP=2 STOPWAIT=1 HANG_WAIT=20 WD_POLL=2
export MOCK_FAKE=$FAKE MOCK_TINY=$SP/dec_rehearsal/tiny MOCK_RECORDER=$D/../rej2/rej2_read_long_vm.py OLDNPZ=$SP/dec_rehearsal/rec/rdec__final__decision.npz
case $sc in
  continue) export FORCE_CONTINUE=1;;
  stop) export FORCE_STOP=1;;
  fail) export MOCK_FAIL=rec1;;
  nogpu) touch $MD/NO_GPU; echo $(( $(date +%s) + 40 )) > $RUN/DEADLINE_EPOCH;;   # no A100 until the deadline -> nothing spent
esac
bash $D/watch_stg_floor.sh > $RUN/watchdog.log 2>&1 & WD=$!
bash $D/overnight_stg.sh > $RUN/driver.out 2>&1; echo "driver exit $?"
wait $WD; echo "watchdog exit $?"; echo "--- driver log tail"; tail -12 $RUN/stg.log; echo "--- watchdog"; cat $RUN/watchdog.log; echo "--- mock sessions left:"; ls $MD/session_* 2>/dev/null || echo none
