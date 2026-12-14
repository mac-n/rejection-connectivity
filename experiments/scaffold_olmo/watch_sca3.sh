#!/bin/bash
# watch_sca3.sh [SEEN]: watches RUN 2 (launch_sca3.sh, session sca2). Exits (notifying Bluey) on: NO GPU, EXEC ENDED (checked every minute), VLLM_FAILED,
# FIRST_SAVED (the first bundle with a finished task: CHECK the per-task saving and the timeout fix, then restart with SEEN=FIRST), IB_EXIT, SESSION GONE.
# Every 5 min: pulls ib.log, vllm.log and the results bundle. A bundle is only accepted if it unpacks (a download from a dying VM can be cut short), and the
# last good one is kept as partial_prev.tgz. Every accepted bundle's task count is logged.
C=~/.local/bin/colab; O=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo/out/run2; SEEN="$1"; TMP=$O/.unpack
until grep -q 'starting the blocking exec' $O/try.log 2>/dev/null; do grep -q 'NO A100\|NO H100\|NO G4' $O/try.log 2>/dev/null && { echo "NO GPU"; tail -5 $O/try.log; exit 0; }; sleep 30; done
count() { rm -rf $TMP; mkdir -p $TMP; tar xzf "$1" -C $TMP 2>/dev/null || { echo -1; return; }; n=0; for f in $(find $TMP -name "*.eval"); do k=$(unzip -l "$f" 2>/dev/null | grep -c " samples/"); n=$((n + k)); done; echo $n; }
for i in $(seq 1 420); do
  sleep 60
  grep -q "exec ended" $O/try.log 2>/dev/null && { echo "EXEC ENDED $(date +%H:%M)"; grep -v "^\[colab\]" $O/exec.log | grep -v "^│\|^╭\|^╰" | tail -12; exit 0; }
  [ $((i % 5)) -ne 0 ] && continue
  $C sessions 2>/dev/null | grep -q "^\[sca2\]" || { echo "SESSION GONE $(date +%H:%M)"; exit 0; }
  for f in ib.log vllm.log; do $C download -s sca2 /content/out/$f $O/vm_$f >/dev/null 2>&1; done
  rm -f $O/partial_dl.tgz; $C download -s sca2 /content/partial.tgz $O/partial_dl.tgz >/dev/null 2>&1
  if [ -s $O/partial_dl.tgz ]; then
    n=$(count $O/partial_dl.tgz)
    if [ "$n" -ge 0 ]; then [ -f $O/partial.tgz ] && cp -p $O/partial.tgz $O/partial_prev.tgz; mv -f $O/partial_dl.tgz $O/partial.tgz; echo "$(date +%H:%M) bundle ok: $n finished tasks" >> $O/bundles.log
    else echo "$(date +%H:%M) bundle BAD (did not unpack), kept the previous one" >> $O/bundles.log; fi
  fi
  grep -q VLLM_FAILED $O/vm_ib.log 2>/dev/null && { echo "VLLM_FAILED"; tail -20 $O/vm_vllm.log; exit 0; }
  ! echo "$SEEN" | grep -q FIRST && [ "${n:-0}" -ge 1 ] && { echo "EVENT FIRST_SAVED $(date +%H:%M): $n task(s) in the bundle"; tail -3 $O/bundles.log; exit 0; }
  grep -q IB_EXIT $O/vm_ib.log 2>/dev/null && { echo "EVENT IB_EXIT $(date +%H:%M)"; grep -e SUMMARY -e IB_EXIT $O/vm_ib.log | tail -6; exit 0; }
done; echo "watcher timed out $(date +%H:%M)"
