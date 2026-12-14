#!/bin/bash
# watch_gjl4.sh: the Gemma lens-only run (session gjl4). Exits (notifying Bluey) on: no launch by the last try, EXEC ENDED (every minute), SESSION GONE, BENCH_DONE
# (first time only, unless SEEN has BENCH), Traceback / out of memory, JL_EXIT. Pulls jl.log every 5 min.
C=~/.local/bin/colab; L=/Users/macn/Documents/project_sprint/experiments/rej2/logs; SEEN="$1"
until grep -q 'starting the blocking exec' $L/gjl4_try.log 2>/dev/null; do grep -q GAVE_UP $L/retry_gjl4_status.txt 2>/dev/null && { echo "no launch: $(cat $L/retry_gjl4_status.txt)"; exit 0; }; sleep 60; done
echo "launched: $(cat $L/retry_gjl4_status.txt 2>/dev/null)"
for i in $(seq 1 300); do
  sleep 60
  grep -q "exec ended" $L/gjl4_try.log 2>/dev/null && { echo "EXEC ENDED $(date +%H:%M)"; grep -v "^\[colab\]" $L/gjl4_exec.log | grep -v "^│\|^╭\|^╰" | tail -8; exit 0; }
  [ $((i % 5)) -ne 0 ] && continue
  $C sessions 2>/dev/null | grep -q "^\[gjl4\]" || { echo "SESSION GONE $(date +%H:%M)"; exit 0; }
  $C download -s gjl4 /content/out/jl.log $L/vm_gjl4_jl.log >/dev/null 2>&1
  grep -q -i -e Traceback -e "out of memory" $L/vm_gjl4_jl.log 2>/dev/null && { echo "EVENT ERROR $(date +%H:%M)"; tail -15 $L/vm_gjl4_jl.log; exit 0; }
  grep -q JL_EXIT $L/vm_gjl4_jl.log 2>/dev/null && { echo "EVENT JL_EXIT $(date +%H:%M)"; tail -8 $L/vm_gjl4_jl.log; exit 0; }
  ! echo "$SEEN" | grep -q BENCH && grep -q BENCH_DONE $L/vm_gjl4_jl.log 2>/dev/null && { echo "EVENT BENCH_DONE $(date +%H:%M)"; grep -e BENCH -e "s per prompt" -e Paris $L/vm_gjl4_jl.log | tail -6; exit 0; }
done; echo "watcher timed out $(date +%H:%M)"
