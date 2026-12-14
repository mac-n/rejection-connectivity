#!/bin/bash
# launch_sca.sh [GPU]: the OLMo-on-ImpossibleBench run on an A100 (Niamh 4 Dec 22:53 "yes please", overnight; full run "with a cap" of 25 units after the probe).
# Driver run_scf_vm2.py (probe -> waits for GO_FULL -> full run). Lessons built in: a one-line exec straight after `new` (a first exec can hang/drop), the Inspect side in
# its own venv (vLLM pins openai 2.54), and the watcher checks every minute whether the exec has ended. Up to 3 tries at the GPU, 3 min apart (16 Nov: A100 503 once, then fine).
C=~/.local/bin/colab; D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; O=$D/out; S=sca; G=${1:-A100}; mkdir -p $O
con() { ( printf '%s; exit\n' "$1"; sleep ${2:-14} ) | $C console -s $S 2>&1 | grep -v "^\[colab\]"; }
echo '{"max_model_len": 65536, "max_tokens": 28000, "max_num_seqs": 8, "max_connections": 8, "kv_fp8": false, "probe": "conflicting:6", "splits": "conflicting:30,oneoff:30,original:20", "exec_hours": 6}' > $O/sca_cfg.json
for k in 1 2 3; do
  echo "$(date +%T) colab new $S $G (try $k)"
  ($C new -s $S --gpu $G > $O/sca_new.log 2>&1 &)
  for i in $(seq 1 30); do sleep 10; if $C sessions 2>/dev/null | grep -q "^\[$S\]"; then break; fi; done
  $C sessions 2>/dev/null | grep -q "^\[$S\]" && break
  echo "$(date +%T) no $G: $(grep -v '^\[colab\]' $O/sca_new.log | grep -i -E 'unavailable|error' | tail -1 | cut -c1-120)"; pkill -f "colab new -s $S"; [ $k -lt 3 ] && sleep 180
done
$C sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "$(date +%T) NO $G after 3 tries"; exit 1; }
echo "$(date +%T) $S up"; $C usage 2>&1 | grep -i -E "rate|balance"
echo 'print("ping ok")' > $O/ping.py; $C exec -s $S --timeout 300 -f $O/ping.py > $O/sca_ping.log 2>&1; grep -v "^\[colab\]" $O/sca_ping.log | tail -1
con "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; mkdir -p /content/out; df -h /content | tail -1"
echo "$(date +%T) installing vllm, inspect-ai, impossiblebench"; $C install -s $S vllm inspect-ai openai "git+https://github.com/safety-research/impossiblebench" 2>&1 | grep -v "^\[colab\]" | tail -1
$C exec -s $S --timeout 900 -f $D/mk_ibenv.py > $O/sca_ibenv.log 2>&1; grep -v "^\[colab\]" $O/sca_ibenv.log | grep IBENV_OK || echo "IBENV FAILED"
for f in run_scaffold.py run_scf_vm2.py probe_report.py; do $C upload -s $S $D/$f /content/$f >/dev/null 2>&1; done
$C upload -s $S $O/sca_cfg.json /content/scf_cfg.json >/dev/null 2>&1
con "ls /content; python3 -c 'import vllm; print(\"vllm\", vllm.__version__)'" 30
echo "$(date +%T) starting the blocking exec"
caffeinate -i $C exec -s $S --timeout 21600 -f $D/run_scf_vm2.py > $O/sca_exec.log 2>&1
echo "$(date +%T) exec ended:"; grep -v "^\[colab\]" $O/sca_exec.log | tail -6
