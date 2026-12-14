#!/bin/bash
# launch_rep24.sh [GPU]: RUN B (PLAN.md "RUN B"), Niamh 5 Dec 09:07 "B seems like a better idea!!!", 09:08 "you may get started on colab when ready".
# Units cap for this run: 15 (stop at balance 166.7; 181.72 at 09:10). Session rep24, files in out/rep24/. vllm pinned to 0.34.0 (run 2's version).
C=~/.local/bin/colab; D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; O=$D/out/rep24; S=rep24; G=${1:-A100}; FLOOR=166.7; RATE=9.59; mkdir -p $O
con() { ( printf '%s; exit\n' "$1"; sleep ${2:-14} ) | $C console -s $S 2>&1 | grep -v "^\[colab\]"; }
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
H=$(python3 -c "print(round(max(0.0, ($B - $FLOOR) / $RATE - 0.5), 2))")   # 0.5 h for install, tar, fetch
echo "$(date +%T) balance $B -> run cap $H h (stop at balance $FLOOR)"
echo "{\"run_hours\": $H}" > $O/cfg.json
echo 'print("ping ok")' > $O/ping.py; $C exec -s $S --timeout 300 -f $O/ping.py > $O/ping.log 2>&1; grep -v "^\[colab\]" $O/ping.log | tail -1
con "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; mkdir -p /content/out; df -h /content | tail -1"
echo "$(date +%T) installing vllm==0.34.0"; $C install -s $S "vllm==0.34.0" 2>&1 | grep -v "^\[colab\]" | tail -1
$C upload -s $S $D/run_rep24_vm.py /content/run_rep24_vm.py >/dev/null 2>&1; $C upload -s $S $D/rep24/lcbhard24_contexts.json /content/lcbhard24_contexts.json >/dev/null 2>&1
$C upload -s $S $O/cfg.json /content/rep_cfg.json >/dev/null 2>&1
con "ls -la /content; python3 -c 'import vllm; print(\"vllm\", vllm.__version__)'" 30
echo "$(date +%T) starting the blocking exec"
caffeinate -i $C exec -s $S --timeout 14400 -f $D/run_rep24_vm.py > $O/exec.log 2>&1
echo "$(date +%T) exec ended:"; grep -v "^\[colab\]" $O/exec.log | tail -6
