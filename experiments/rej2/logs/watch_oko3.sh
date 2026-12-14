#!/bin/bash
# watch_oko3.sh [SEEN]: job 6d (session oko3). Exits (notifying Bluey) on: NO L4, EXEC ENDED (checked every minute), SESSION GONE, Traceback, FIRST_ARM (first ARM_DONE,
# unless SEEN has FIRST), OKO_EXIT. Every 5 min pulls oko3.log and the three arms' jsonl files (rows are written one by one on the VM) to out/oko3/ on the laptop.
C=~/.local/bin/colab; L=/Users/macn/Documents/project_sprint/experiments/rej2/logs; O=/Users/macn/Documents/project_sprint/experiments/rej2/out/oko3; SEEN="$1"; S=${S:-oko3}; mkdir -p $O
until grep -q 'starting the blocking exec' $L/oko3_try.log 2>/dev/null; do grep -q 'NO L4' $L/oko3_try.log 2>/dev/null && { echo "NO L4"; tail -3 $L/oko3_try.log; exit 0; }; sleep 30; done
for i in $(seq 1 300); do
  sleep 60
  grep -q "exec ended" $L/oko3_try.log 2>/dev/null && { echo "EXEC ENDED $(date +%H:%M)"; grep -v "^\[colab\]" $L/oko3_exec.log | grep -v "^│\|^╭\|^╰" | tail -6; exit 0; }
  [ $((i % 5)) -ne 0 ] && continue
  $C sessions 2>/dev/null | grep -q "^\[$S\]" || { echo "SESSION GONE $(date +%H:%M)"; exit 0; }
  $C download -s $S /content/out/oko3.log $O/vm_oko3.log >/dev/null 2>&1
  for a in hubs18 rand18 none; do $C download -s $S /content/out/oko3/oko_$a.jsonl $O/oko_$a.jsonl.dl >/dev/null 2>&1 && [ -s $O/oko_$a.jsonl.dl ] && mv -f $O/oko_$a.jsonl.dl $O/oko_$a.jsonl; done
  echo "$(date +%H:%M) rows: $(for a in hubs18 rand18 none; do printf '%s=%s ' $a $(cat $O/oko_$a.jsonl 2>/dev/null | wc -l | tr -d ' '); done)" >> $O/pulls.log
  grep -q Traceback $O/vm_oko3.log 2>/dev/null && { echo "EVENT TRACEBACK $(date +%H:%M)"; tail -12 $O/vm_oko3.log; exit 0; }
  grep -q OKO_EXIT $O/vm_oko3.log 2>/dev/null && { echo "EVENT OKO_EXIT $(date +%H:%M)"; grep -e ARM_DONE -e OKO_EXIT $O/vm_oko3.log; tail -1 $O/pulls.log; exit 0; }
  ! echo "$SEEN" | grep -q FIRST && grep -q ARM_DONE $O/vm_oko3.log 2>/dev/null && { echo "EVENT FIRST_ARM $(date +%H:%M)"; grep -e "arm " -e ARM_DONE $O/vm_oko3.log | cut -c1-200; tail -1 $O/pulls.log; exit 0; }
done; echo "watcher timed out $(date +%H:%M)"
