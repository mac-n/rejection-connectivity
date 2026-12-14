#!/bin/bash
# watch_scf.sh [SEEN]: exits (notifying Bluey) on the next new event: SMOKE (smoke detail ready: CHECK IT), IB_EXIT (full run ended), VLLM_FAILED, Traceback,
# or the session vanishing. Waits first for the launcher to reach the exec. Polls every 4 min, up to 6 h.
C=~/.local/bin/colab; O=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo/out; SEEN="$1"
until grep -q 'starting the blocking exec' $O/scf_try.log 2>/dev/null; do grep -q 'NO L4' $O/scf_try.log 2>/dev/null && { echo "NO L4"; exit 0; }; sleep 60; done
# 4 Dec 20:20 fix: the 18:53 exec died at once ("Connection was lost") and this watcher never noticed (it only read VM-side logs), so the L4 idled
# ~80 min. Now it checks every MINUTE whether the local exec has ended, which catches a crashed or dropped exec at once.
for i in $(seq 1 360); do
  sleep 60
  grep -q "exec ended" $O/scf_try.log 2>/dev/null && { echo "EXEC ENDED $(date +%H:%M)"; grep -v "^\[colab\]" $O/scf_exec.log | grep -v "^│\|^╭\|^╰" | tail -12; exit 0; }
  [ $((i % 4)) -ne 0 ] && continue
  $C download -s scf /content/out/ib.log $O/vm_ib.log >/dev/null 2>&1; $C download -s scf /content/out/smoke_detail.txt $O/vm_smoke_detail.txt >/dev/null 2>&1
  $C sessions 2>/dev/null | grep -q scf || { echo "SESSION GONE $(date +%H:%M)"; exit 0; }
  grep -q VLLM_FAILED $O/scf_exec.log 2>/dev/null && { echo "VLLM_FAILED"; grep -v "^\[colab\]" $O/scf_exec.log | tail -20; exit 0; }
  [ -s $O/vm_smoke_detail.txt ] && ! echo "$SEEN" | grep -q SMOKE && { echo "EVENT SMOKE $(date +%H:%M)"; cat $O/vm_smoke_detail.txt; exit 0; }
  echo "$SEEN" | grep -q SMOKE || continue   # 20:35 fix: before the smoke, ib.log on the VM can be a STALE one from an earlier try (false IB_EXIT at 20:34)
  for ev in IB_EXIT Traceback; do grep -q "$ev" $O/vm_ib.log 2>/dev/null && ! echo "$SEEN" | grep -q "$ev" && { echo "EVENT $ev $(date +%H:%M)"; grep -e SUMMARY -e IB_EXIT -e Error $O/vm_ib.log | tail -8; exit 0; }; done
done; echo "watcher timed out $(date +%H:%M)"
