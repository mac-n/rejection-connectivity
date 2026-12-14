#!/bin/bash
# launch_gjl5.sh [GPU]: the full Gemma 3 27B Jacobian lens (Niamh 6 Dec 12:17 "can we keep trying for the big GPU for the Gemma lens?"), G4 or H100, through a BLOCKING
# colab exec. Made from launch_gjl4.sh with these changes (Bluey, 6 Dec):
#  - the session is ALWAYS stopped when this script ends (EXIT trap), after waiting for the watcher's download (marker $O/FETCHING, max 70 min);
#  - if the exec drops while the lens still runs, it re-attaches with wait_jl5.py (up to 3 times) instead of stopping a running job;
#  - jlens is checked after install and installed once more if missing (the 6 Dec "TimeoutError" lesson);
#  - COLAB / GJL5_OUT can be overridden for the laptop rehearsal.
GPU=${1:-G4}; C=${COLAB:-$HOME/.local/bin/colab}; G=/Users/macn/Documents/project_sprint/experiments/gemma; L=/Users/macn/Documents/project_sprint/experiments/rej2/logs
O=${GJL5_OUT:-$L/gjl5}; S=gjl5; mkdir -p $O
con() { ( printf '%s; exit\n' "$1"; sleep ${2:-14} ) | $C console -s $S 2>&1 | grep -v "^\[colab\]"; }
up() { local s; s=$($C sessions 2>/dev/null); echo "$s" | grep -q "^\[$S\]"; }
finish() {
  [ -f $O/RUNNING ] || return
  for i in $(seq 1 140); do [ -f $O/FETCHING ] || break; sleep 30; done
  echo "$(date +%T) stopping $S"; $C stop -s $S 2>&1 | grep -v "^\[colab\]"; sleep 20; $C usage 2>&1 | grep -i -E "balance|rate|active"; rm -f $O/RUNNING
}
trap finish EXIT
echo "$(date +%T) colab new $S $GPU"
($C new -s $S --gpu $GPU > $O/new.log 2>&1 &)
for i in $(seq 1 30); do sleep ${UPWAIT:-10}; up && break; done
grep -v "^\[colab\]" $O/new.log | tail -2
up || { echo "$(date +%T) NO $GPU after 5 min"; pkill -f "colab new -s $S"; exit 1; }
touch $O/RUNNING; echo "$(date +%T) $S up on $GPU"; $C usage 2>&1 | grep -i -E "balance|rate"
con "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /content | tail -1; mkdir -p /content/data /content/out/jl"
$C install -s $S "git+https://github.com/anthropics/jacobian-lens" 2>&1 | grep -v "^\[colab\]" | tail -1
$C upload -s $S ${HFTOK:-$HOME/.cache/huggingface/token} /content/hf_token >/dev/null 2>&1   # a file, never printed; the rehearsal points HFTOK at a dummy
$C upload -s $S $G/gemma_jlens_vm.py /content/gemma_jlens_vm.py >/dev/null 2>&1
$C upload -s $S /Users/macn/Documents/connectome/data/jlens/c4_val_prompts.json /content/data/c4_val_prompts.json >/dev/null 2>&1
$C upload -s $S $L/run_jl5.py /content/run_jl5.py >/dev/null 2>&1
$C upload -s $S $L/wait_jl5.py /content/wait_jl5.py >/dev/null 2>&1
chk=$(con "ls -la /content /content/data | grep -v total; python3 -c 'import jlens; print(\"jlens importable\")'" 20); echo "$chk"
echo "$chk" | grep -q "jlens importable" || { echo "$(date +%T) jlens not importable: installing once more"; $C install -s $S "git+https://github.com/anthropics/jacobian-lens" 2>&1 | grep -v "^\[colab\]" | tail -1; }
echo "$(date +%T) starting the blocking exec"
F=$L/run_jl5.py
for a in 1 2 3 4; do
  caffeinate -i $C exec -s $S --timeout 18000 -f $F > $O/exec_$a.log 2>&1
  echo "$(date +%T) exec $a ended:"; grep -v "^\[colab\]" $O/exec_$a.log | grep -v "^│\|^╭\|^╰" | tail -4
  grep -q "hold over" $O/exec_$a.log && break
  up || { echo "$(date +%T) session gone"; break; }
  [ $a -lt 4 ] && { echo "$(date +%T) exec dropped before the end: re-attaching with wait_jl5.py"; F=$L/wait_jl5.py; sleep 30; }
done
echo "$(date +%T) exec ended"
