#!/bin/bash
# launch_gjl4.sh [GPU]: the full Gemma lens ONLY (Niamh 5 Dec 09:17 "gemma lens!"), G4 or H100, through a BLOCKING colab exec. Made from launch_gjl3.sh (job 6a).
# Ends (and notifies) when the exec ends: lens done + fetched/hold over, or failure. caffeinate keeps the Mac awake while it runs.
GPU=${1:-G4}; C=~/.local/bin/colab; G=/Users/macn/Documents/project_sprint/experiments/gemma; L=/Users/macn/Documents/project_sprint/experiments/rej2/logs; S=gjl4
con() { ( printf '%s; exit\n' "$1"; sleep ${2:-14} ) | $C console -s $S 2>&1 | grep -v "^\[colab\]"; }
echo "$(date +%T) colab new $S $GPU"
($C new -s $S --gpu $GPU > $L/gjl4_new.log 2>&1 &)
for i in $(seq 1 30); do sleep 10; if $C sessions 2>/dev/null | grep -q "$S"; then break; fi; done
grep -v "^\[colab\]" $L/gjl4_new.log | tail -2
$C sessions 2>/dev/null | grep -q "$S" || { echo "$(date +%T) NO $GPU after 5 min"; pkill -f "colab new -s $S"; exit 1; }
echo "$(date +%T) $S up"; con "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /content | tail -1; mkdir -p /content/data /content/out/jl /content/out/ko"
$C install -s $S "git+https://github.com/anthropics/jacobian-lens" 2>&1 | grep -v "^\[colab\]" | tail -1
$C upload -s $S ~/.cache/huggingface/token /content/hf_token >/dev/null 2>&1
$C upload -s $S $G/gemma_jlens_vm.py /content/gemma_jlens_vm.py >/dev/null 2>&1
$C upload -s $S /Users/macn/Documents/connectome/data/jlens/c4_val_prompts.json /content/data/c4_val_prompts.json >/dev/null 2>&1
$C upload -s $S $L/run_jl_only.py /content/run_jl_only.py >/dev/null 2>&1
con "ls -la /content /content/data | grep -v total; python3 -c 'import jlens; print(\"jlens importable\")'" 20
echo "$(date +%T) starting the blocking exec"
caffeinate -i $C exec -s $S --timeout 14400 -f $L/run_jl_only.py > $L/gjl4_exec.log 2>&1
echo "$(date +%T) exec ended:"; grep -v "^\[colab\]" $L/gjl4_exec.log | tail -5
