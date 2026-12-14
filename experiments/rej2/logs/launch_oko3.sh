#!/bin/bash
# launch_oko3.sh: job 6d (OLMo group knock-out: 18 tightening hubs vs 18 matched random; NEXT_MACHINE_PLAN) on an L4, run through a BLOCKING colab exec. Ends when the exec ends.
C=~/.local/bin/colab; L=/Users/macn/Documents/project_sprint/experiments/rej2/logs; X=/Users/macn/Documents/project_sprint/experiments; S=${S:-oko3}   # 5 Dec 09:35: S=rep24 reuses run B's A100 (no L4 available at 09:27)
con() { ( printf '%s; exit\n' "$1"; sleep ${2:-14} ) | $C console -s $S 2>&1 | grep -v "^\[colab\]"; }
if $C sessions 2>/dev/null | grep -q "^\[$S\]"; then echo "$(date +%T) reusing the running session $S"; else
echo "$(date +%T) colab new $S L4"
($C new -s $S --gpu L4 > $L/oko3_new.log 2>&1 &)
for i in $(seq 1 30); do sleep 10; if $C sessions 2>/dev/null | grep -q "$S"; then break; fi; done; fi
$C sessions 2>/dev/null | grep -q "$S" || { echo "$(date +%T) NO L4 after 5 min"; grep -v "^\[colab\]" $L/oko3_new.log | tail -1; pkill -f "colab new -s $S"; exit 1; }
echo "$(date +%T) $S up"; con "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; mkdir -p /content/data /content/out/oko3"
$C upload -s $S $X/gnh/olmo_ko_continue_vm.py /content/olmo_ko_continue_vm.py >/dev/null 2>&1
$C upload -s $S $X/gnh/units/oko_prompts.json /content/data/oko_prompts.json >/dev/null 2>&1
$C upload -s $S $X/gnh/units/oko3_sets.json /content/data/oko3_sets.json >/dev/null 2>&1
$C upload -s $S $L/run_oko3.py /content/run_oko3.py >/dev/null 2>&1
con "ls -la /content /content/data | grep -v total" 16
echo "$(date +%T) starting the blocking exec"
caffeinate -i $C exec -s $S --timeout 14400 -f $L/run_oko3.py > $L/oko3_exec.log 2>&1
echo "$(date +%T) exec ended:"; grep -v "^\[colab\]" $L/oko3_exec.log | tail -4
