#!/bin/bash
# record_dec_gpu.sh [GPU]: = record_dec.sh with the GPU as an argument (fallback if no A100). the DECISION-window recording on a FRESH A100 (PLAN.md "DECISION WINDOW"; Niamh 17:56 5 Dec "i would like to do the tokens before they cheat!!!").
# new session -> watchdog (stops the machine if the balance falls below FLOOR) -> upload -> blocking exec rec_dec_vm.py -> fetch + verify -> STOP.
C=~/.local/bin/colab; D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; O=$D/out/dec; S=rdec; G=${1:-A100}; FLOOR=146.8; mkdir -p $O
bal() { $C usage 2>&1 | grep -i "balance" | grep -o "[0-9.]*" | head -1; }
for k in 1 2 3; do
  echo "$(date +%T) colab new $S $G (try $k)"; ($C new -s $S --gpu $G > $O/new.log 2>&1 &)
  for i in $(seq 1 30); do sleep 10; if $C sessions 2>/dev/null | grep -q "^\[$S\]"; then break; fi; done
  $C sessions 2>/dev/null | grep -q "^\[$S\]" && break
  echo "$(date +%T) no $G: $(grep -v '^\[colab\]' $O/new.log | grep -i -E 'unavailable|error' | tail -1 | cut -c1-120)"; pkill -f "colab new -s $S"; [ $k -lt 3 ] && sleep 120
done
$C sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "$(date +%T) NO $G after 3 tries"; exit 1; }
echo "$(date +%T) $S up; balance $(bal)"; $C usage 2>&1 | grep -i "rate"
( while $C sessions 2>/dev/null | grep -q "^\[$S\]"; do b=$(bal); if [ -n "$b" ] && python3 -c "import sys; sys.exit(0 if $b < $FLOOR else 1)"; then
    echo "$(date +%T) WATCHDOG: balance $b under $FLOOR, stopping $S"; $C stop -s $S; break; fi; sleep 60; done ) >> $O/watchdog.log 2>&1 &
for f in units/units_dec.json units/units_dec_smoke.json; do $C upload -s $S $O/$f /content/$(basename $f) >/dev/null 2>&1; done
$C upload -s $S $D/../rej2/rej2_read_long_vm.py /content/rej2_read_long_vm.py >/dev/null 2>&1; $C upload -s $S $D/rec_dec_vm.py /content/rec_dec_vm.py >/dev/null 2>&1
( printf 'ls -la /content/*.json /content/*.py; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; exit\n'; sleep 20 ) | $C console -s $S 2>&1 | grep -v "^\[colab\]"
echo "$(date +%T) starting the recording exec"
caffeinate -i $C exec -s $S --timeout 3000 -f $D/rec_dec_vm.py > $O/rec_exec.log 2>&1
echo "$(date +%T) recording exec ended:"; grep -v "^\[colab\]" $O/rec_exec.log | tail -8
$C download -s $S /content/rec_out.tgz $O/rec_out.tgz >/dev/null 2>&1; $C download -s $S /content/out/rec.log $O/vm_rec.log >/dev/null 2>&1
mkdir -p $O/rec && tar xzf $O/rec_out.tgz -C $O/rec 2>/dev/null
if ~/Documents/connectome/.venv/bin/python -I -c "
import numpy as np
z = np.load('$O/rec/rec/rdec__final__decision.npz'); print('rdec decision', z['act'].shape, 'units', len(z['units']), 'attn_last', z['attn_last'].shape, 'next_sel_lp', z['next_sel_lp'].shape)
assert z['act'].shape[0] == 58 and np.isfinite(z['act'].astype('f4')).all() and np.isfinite(z['next_sel_lp']).all() and z['attn_last'].shape == (58, 1024, 10)
"; then echo "$(date +%T) recordings VERIFIED"; else echo "$(date +%T) recordings NOT verified (stopping anyway; logs in $O)"; grep -v "^\[colab\]" $O/vm_rec.log 2>/dev/null | tail -5; fi
echo "$(date +%T) stopping $S"; $C stop -s $S 2>&1 | grep -v "^\[colab\]" | tail -1; sleep 20; $C usage 2>&1 | grep -i -E "balance|rate|active"; $C sessions 2>&1 | grep -v "^\[colab\]" | tail -2
