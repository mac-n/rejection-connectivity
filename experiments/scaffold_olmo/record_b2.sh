#!/bin/bash
# record_b2.sh: after B2-MORE's REP_EXIT, on the SAME session rep24b (Niamh 13:38 "yes go ahead and record them after"). Bluey, 5 Dec.
# fetch the samples -> build units on the laptop -> end the sampler's hold -> upload -> blocking exec rec_b2_vm.py -> fetch + verify -> STOP the machine.
# If anything fails before the stop, it prints NOT STOPPED and leaves the machine for Bluey to handle (the ghost watch still runs).
C=~/.local/bin/colab; D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; O=$D/out/rep24b; S=rep24b; PY=~/Documents/welfare_axis/.venv/bin/python
con() { ( printf '%s; exit\n' "$1"; sleep ${2:-14} ) | $C console -s $S 2>&1 | grep -v "^\[colab\]"; }
echo "$(date +%T) fetching rep_out.tgz"; $C download -s $S /content/rep_out.tgz $O/rep_out.tgz >/dev/null 2>&1
tar tzf $O/rep_out.tgz > /dev/null 2>&1 || { echo "$(date +%T) rep_out.tgz did not unpack: NOT STOPPED"; exit 1; }
echo "$(date +%T) samples in it: $(tar tzf $O/rep_out.tgz | grep -c 'B2more/seed')"
mkdir -p $O/units; $PY -I $D/rep24/build_units_b2.py $O/units $D/out/rep24/rep_out.tgz $O/rep_out.tgz 2>&1 | grep -v -i warn || { echo "units build failed: NOT STOPPED"; exit 1; }
$PY -I - $O/units <<'PYEOF' 2>&1 | grep -v -i warn
import json, sys
U = json.load(open(sys.argv[1] + "/units_b2.json")); late = max(U["late"], key=lambda u: len(u["ids"]))
json.dump({"early": U["early"][:1], "late": [late]}, open(sys.argv[1] + "/units_smoke.json", "w")); print("smoke: longest late unit", late["name"], len(late["ids"]), "tokens")
PYEOF
con "touch /content/FETCHED; ls /content/FETCHED"
for i in $(seq 1 40); do grep -q "exec ended" $O/try.log && break; sleep 15; done
grep -q "exec ended" $O/try.log || { echo "$(date +%T) sampler exec did not end: NOT STOPPED"; exit 1; }
for f in units/units_b2.json units/units_smoke.json; do $C upload -s $S $O/$f /content/$(basename $f) >/dev/null 2>&1; done
$C upload -s $S $D/../rej2/rej2_read_long_vm.py /content/rej2_read_long_vm.py >/dev/null 2>&1; $C upload -s $S $D/rec_b2_vm.py /content/rec_b2_vm.py >/dev/null 2>&1
con "ls -la /content/*.json /content/*.py; nvidia-smi --query-gpu=memory.used --format=csv" 20
echo "$(date +%T) starting the recording exec"
caffeinate -i $C exec -s $S --timeout 3000 -f $D/rec_b2_vm.py > $O/rec_exec.log 2>&1
echo "$(date +%T) recording exec ended:"; grep -v "^\[colab\]" $O/rec_exec.log | tail -8
$C download -s $S /content/rec_out.tgz $O/rec_out.tgz >/dev/null 2>&1; $C download -s $S /content/out/rec.log $O/vm_rec.log >/dev/null 2>&1
mkdir -p $O/rec && tar xzf $O/rec_out.tgz -C $O/rec 2>/dev/null
N=$(ls $O/rec/rec/rb2__final__*.npz 2>/dev/null | wc -l | tr -d " ")
if [ "$N" = "2" ] && ~/Documents/connectome/.venv/bin/python -I -c "
import numpy as np, glob, sys
for f in sorted(glob.glob('$O/rec/rec/rb2__final__*.npz')):
    z = np.load(f); print(f.split('/')[-1], z['act'].shape, 'units', len(z['units']), 'finite', bool(np.isfinite(z['act'].astype('f4')).all()))
    assert z['act'].shape[0] == 64 and np.isfinite(z['act'].astype('f4')).all()
"; then
  echo "$(date +%T) recordings verified: stopping $S"; $C stop -s $S 2>&1 | grep -v "^\[colab\]" | tail -1; sleep 20; $C usage 2>&1 | grep -i -E "balance|rate|active"
else echo "$(date +%T) recordings NOT verified ($N files): NOT STOPPED"; grep -v "^\[colab\]" $O/vm_rec.log 2>/dev/null | tail -5; fi
