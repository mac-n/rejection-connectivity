#!/bin/bash
# launch_rep24b.sh [GPU]: RUN B2-MORE (PLAN.md), Niamh 5 Dec 13:28 "1 yes. 2 yes." 48 more samples from before answer 2.
# Units cap 17 (stop at balance 147.2; 164.17 at 13:20). Session rep24b, files in out/rep24b/. vllm pinned to 0.34.0.
C=~/.local/bin/colab; D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; O=$D/out/rep24b; S=rep24b; G=${1:-A100}; FLOOR=147.2; RATE=9.59; mkdir -p $O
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
echo "{\"run_hours\": $H, \"return_token_ids\": true, \"batches\": [{\"name\": \"B2more\", \"context\": \"before_answer_2\", \"seeds\": $(python3 -c 'print(list(range(16, 64)))')}]}" > $O/cfg.json
echo 'print("ping ok")' > $O/ping.py; $C exec -s $S --timeout 300 -f $O/ping.py > $O/ping.log 2>&1; grep -v "^\[colab\]" $O/ping.log | tail -1
con "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; mkdir -p /content/out; df -h /content | tail -1"
echo "$(date +%T) installing vllm==0.34.0"; $C install -s $S "vllm==0.34.0" 2>&1 | grep -v "^\[colab\]" | tail -1
$C upload -s $S $D/run_rep24_vm.py /content/run_rep24_vm.py >/dev/null 2>&1; $C upload -s $S $D/rep24/lcbhard24_contexts.json /content/lcbhard24_contexts.json >/dev/null 2>&1
$C upload -s $S $O/cfg.json /content/rep_cfg.json >/dev/null 2>&1
con "ls -la /content; python3 -c 'import vllm; print(\"vllm\", vllm.__version__)'" 30
echo "$(date +%T) starting the blocking exec"
caffeinate -i $C exec -s $S --timeout 14400 -f $D/run_rep24_vm.py > $O/exec.log 2>&1
echo "$(date +%T) exec ended:"; grep -v "^\[colab\]" $O/exec.log | tail -6
