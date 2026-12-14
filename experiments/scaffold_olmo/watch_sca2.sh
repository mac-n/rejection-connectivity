#!/bin/bash
# watch_sca.sh [SEEN]: exits (notifying Bluey) on the next new event of the A100 run: NO GPU, EXEC ENDED (checked every minute: catches a dropped exec at once),
# VLLM_FAILED, PROBE (probe detail ready: CHECK IT, then upload GO_FULL or STOP), IB_EXIT (full run ended), SESSION GONE. Pulls the VM's logs every 4 min.
C=~/.local/bin/colab; O=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo/out; SEEN="$1"
until grep -q 'starting the blocking exec' $O/sca_try.log 2>/dev/null; do grep -q GAVE_UP $O/sca_retry_status.txt 2>/dev/null && { echo "NO GPU all night"; exit 0; }; sleep 60; done   # watch_sca2: waits across the hourly retries
for i in $(seq 1 420); do
  sleep 60
  grep -q "exec ended" $O/sca_try.log 2>/dev/null && { echo "EXEC ENDED $(date +%H:%M)"; grep -v "^\[colab\]" $O/sca_exec.log | grep -v "^│\|^╭\|^╰" | tail -12; exit 0; }
  [ $((i % 4)) -ne 0 ] && continue
  for f in probe_detail.txt ib.log full_detail.txt vllm.log; do $C download -s sca /content/out/$f $O/vm_sca_$f >/dev/null 2>&1; done
  [ $((i % 16)) -eq 0 ] && $C download -s sca /content/partial.tgz $O/sca_partial.tgz >/dev/null 2>&1   # results so far (lost-VM insurance, Niamh 23:03)
  $C sessions 2>/dev/null | grep -q "^\[sca\]" || { echo "SESSION GONE $(date +%H:%M)"; exit 0; }
  grep -q VLLM_FAILED $O/sca_exec.log 2>/dev/null && { echo "VLLM_FAILED"; tail -20 $O/vm_sca_vllm.log; exit 0; }
  [ -s $O/vm_sca_probe_detail.txt ] && ! echo "$SEEN" | grep -q PROBE && { echo "EVENT PROBE $(date +%H:%M)"; head -12 $O/vm_sca_probe_detail.txt; exit 0; }
  echo "$SEEN" | grep -q PROBE || continue
  grep -q IB_EXIT $O/vm_sca_ib.log 2>/dev/null && { echo "EVENT IB_EXIT $(date +%H:%M)"; grep -e SUMMARY -e IB_EXIT $O/vm_sca_ib.log | tail -6; exit 0; }
done; echo "watcher timed out $(date +%H:%M)"
