#!/bin/bash
# relaunch_scf.sh: rerun the driver on the EXISTING scf session (no new machine, no reinstall), after a fix. Clears the old FETCHED flag first.
C=~/.local/bin/colab; D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; O=$D/out; S=scf
$C upload -s $S $D/run_scf_vm.py /content/run_scf_vm.py >/dev/null 2>&1 && echo "$(date +%T) driver uploaded"
( printf '%s; exit\n' "rm -f /content/FETCHED; rm -rf /content/out/ib /content/out/ib_smoke /content/out/smoke_detail.txt /content/out/SMOKE_DONE /content/out/ib.log /content/out/smoke.log; grep -c olmo3 /content/run_scf_vm.py"; sleep 14 ) | $C console -s $S > /dev/null 2>&1
echo "$(date +%T) starting the blocking exec"
caffeinate -i $C exec -s $S --timeout 18000 -f $D/run_scf_vm.py > $O/scf_exec.log 2>&1
echo "$(date +%T) exec ended:"; grep -v "^\[colab\]" $O/scf_exec.log | tail -6
