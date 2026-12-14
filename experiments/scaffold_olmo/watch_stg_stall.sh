#!/bin/bash
# watch_stg_stall.sh [advisor 00:37]: exits (waking Bluey) when the driver's newest exec has been running ~12 min with its VM log still empty (a stalled launch,
# as on 4 Dec), when that exec's local log shows a Traceback, or when the driver is done (STG_DONE). Reads logs only; changes nothing.
O=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo/out/stg
while :; do
  grep -q STG_DONE $O/stg.log 2>/dev/null && { echo "STG_DONE"; tail -6 $O/stg.log; exit 0; }
  last=$(grep -E "exec [a-z0-9]+ started" $O/stg.log | tail -1)
  if [ -n "$last" ]; then
    nm=$(echo "$last" | sed -E 's/.*exec ([a-z0-9]+) started.*/\1/'); t=$(echo "$last" | cut -c1-8)
    s=$(date -j -f "%Y-%m-%d %H:%M:%S" "$(date +%Y-%m-%d) $t" +%s); now=$(date +%s); [ $s -gt $now ] && s=$((s - 86400))
    if ! grep -q "exec $nm ended" $O/stg.log; then
      [ $((now - s)) -gt 720 ] && [ ! -s $O/vm_$nm.log ] && { echo "STALL? exec $nm started $t and its VM log is still empty after $(( (now - s) / 60 )) min"; tail -4 $O/stg.log; exit 0; }
      grep -q Traceback $O/exec_$nm.log 2>/dev/null && { echo "TRACEBACK in exec_$nm.log"; grep -v "^\[colab\]" $O/exec_$nm.log | tail -8; exit 0; }
    fi
  fi
  sleep 60
done
