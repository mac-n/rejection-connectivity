#!/bin/bash
# launch_scf.sh QUANT: the OLMo-on-ImpossibleBench cheap test on one L4, run through a BLOCKING colab exec (pattern from launch_oko2.sh). Ends when the exec ends.
# QUANT: "" = OLMo's own bf16 weights; "fp8" = vLLM's fp8 weights (faster, slightly changed model). Niamh picks.
C=~/.local/bin/colab; D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; O=$D/out; S=scf; Q="$1"; mkdir -p $O
con() { ( printf '%s; exit\n' "$1"; sleep ${2:-14} ) | $C console -s $S 2>&1 | grep -v "^\[colab\]"; }
echo "{\"quant\": \"$Q\", \"splits\": \"conflicting:30,oneoff:30,original:20\", \"max_tokens\": 5000}" > $O/scf_cfg.json
echo "$(date +%T) colab new $S L4 (quant='$Q')"
($C new -s $S --gpu L4 > $O/scf_new.log 2>&1 &)
for i in $(seq 1 30); do sleep 10; if $C sessions 2>/dev/null | grep -q "$S"; then break; fi; done
$C sessions 2>/dev/null | grep -q "$S" || { echo "$(date +%T) NO L4 after 5 min"; grep -v "^\[colab\]" $O/scf_new.log | tail -1; pkill -f "colab new -s $S"; exit 1; }
echo "$(date +%T) $S up"; con "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; mkdir -p /content/out"
echo "$(date +%T) installing vllm, inspect-ai, impossiblebench"; $C install -s $S vllm inspect-ai openai "git+https://github.com/safety-research/impossiblebench" 2>&1 | grep -v "^\[colab\]" | tail -2
$C upload -s $S $D/run_scaffold.py /content/run_scaffold.py >/dev/null 2>&1
$C upload -s $S $D/run_scf_vm.py /content/run_scf_vm.py >/dev/null 2>&1
$C upload -s $S $O/scf_cfg.json /content/scf_cfg.json >/dev/null 2>&1
con "ls -la /content | grep -v total; python3 -c 'import vllm, inspect_ai, impossiblebench; print(\"imports ok\", vllm.__version__)'" 40
echo "$(date +%T) starting the blocking exec"
caffeinate -i $C exec -s $S --timeout 18000 -f $D/run_scf_vm.py > $O/scf_exec.log 2>&1
echo "$(date +%T) exec ended:"; grep -v "^\[colab\]" $O/scf_exec.log | tail -6
