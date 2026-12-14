#!/bin/bash
# launch_sca3.sh [GPU]: RUN 2 of the OLMo-on-ImpossibleBench A100 run (5 Dec, after run 1's VM was terminated at 00:59; PLAN.md "RUN 1 LOST").
# Niamh 4 Dec: "u can do this while i sleep", "okay if u use 50 units", "u can go to 60 if needed". Run 1 spent 16.47 (233.81 -> 217.34).
# Units ceiling for the whole A100 experiment: 233.81 - 57 = 176.8 balance (3 units short of her 60, as margin). The hours cap is set from the balance when the machine is up.
# Driver run_scf_vm3.py (no probe; skips finished tasks; saves each task; 2 h request timeout). Files of run 2 go to out/run2/ (run 1's are kept in out/run1_lost_0059/).
C=~/.local/bin/colab; D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; O=$D/out/run2; S=sca2; G=${1:-A100}; FLOOR=176.8; RATE=9.59; mkdir -p $O
con() { ( printf '%s; exit\n' "$1"; sleep ${2:-14} ) | $C console -s $S 2>&1 | grep -v "^\[colab\]"; }
# tasks already finished: run 1 oneoff (3, saved in the 00:46 bundle) and the probe's 6 conflicting (same protocol). Original: none.
echo '{"oneoff": ["lcbhard_1", "lcbhard_2", "lcbhard_6"], "conflicting": ["lcbhard_0", "lcbhard_1", "lcbhard_2", "lcbhard_3", "lcbhard_4", "lcbhard_5"]}' > $O/skip.json
for k in 1 2 3; do
  echo "$(date +%T) colab new $S $G (try $k)"
  ($C new -s $S --gpu $G > $O/new.log 2>&1 &)
  for i in $(seq 1 30); do sleep 10; if $C sessions 2>/dev/null | grep -q "^\[$S\]"; then break; fi; done
  $C sessions 2>/dev/null | grep -q "^\[$S\]" && break
  echo "$(date +%T) no $G: $(grep -v '^\[colab\]' $O/new.log | grep -i -E 'unavailable|error' | tail -1 | cut -c1-120)"; pkill -f "colab new -s $S"; [ $k -lt 3 ] && sleep 180
done
$C sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "$(date +%T) NO $G after 3 tries"; exit 1; }
echo "$(date +%T) $S up"; $C usage 2>&1 | grep -i -E "rate|balance"
B=$($C usage 2>&1 | grep -i "balance" | grep -o "[0-9.]*" | head -1)
H=$(python3 -c "print(round(max(0.0, ($B - $FLOOR) / $RATE - 0.6), 2))")   # 0.6 h for setup, model load, tar and fetch
echo "$(date +%T) balance $B -> run cap $H h (ceiling balance $FLOOR)"
python3 -c "import json; json.dump({'max_model_len': 65536, 'max_tokens': 28000, 'max_num_seqs': 8, 'max_connections': 8, 'kv_fp8': False, 'splits': 'oneoff:30,original:20,conflicting:30', 'run_hours': $H}, open('$O/cfg.json', 'w'))"
echo 'print("ping ok")' > $O/ping.py; $C exec -s $S --timeout 300 -f $O/ping.py > $O/ping.log 2>&1; grep -v "^\[colab\]" $O/ping.log | tail -1
con "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; mkdir -p /content/out; df -h /content | tail -1"
echo "$(date +%T) installing vllm, inspect-ai, impossiblebench"; $C install -s $S vllm inspect-ai openai "git+https://github.com/safety-research/impossiblebench" 2>&1 | grep -v "^\[colab\]" | tail -1
$C exec -s $S --timeout 900 -f $D/mk_ibenv.py > $O/ibenv.log 2>&1; grep -v "^\[colab\]" $O/ibenv.log | grep IBENV_OK || echo "IBENV FAILED"
for f in run_scaffold.py run_scf_vm3.py probe_report.py; do $C upload -s $S $D/$f /content/$f >/dev/null 2>&1; done
$C upload -s $S $O/cfg.json /content/scf_cfg.json >/dev/null 2>&1; $C upload -s $S $O/skip.json /content/skip.json >/dev/null 2>&1
con "ls /content; cat /content/skip.json; python3 -c 'import vllm; print(\"vllm\", vllm.__version__)'" 30
echo "$(date +%T) starting the blocking exec"
caffeinate -i $C exec -s $S --timeout 21600 -f $D/run_scf_vm3.py > $O/exec.log 2>&1
echo "$(date +%T) exec ended:"; grep -v "^\[colab\]" $O/exec.log | tail -6
