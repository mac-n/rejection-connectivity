#!/bin/bash
# colab_ghost_watch.sh: Niamh 4 Dec 23:11: "a failed or dropped allocation can leave a 'ghost' session on the backend, triggering a precondition failed error
# on subsequent attempts even when colab status reports no active sessions." A ghost could also BILL with nothing running on it.
# Every 10 min: Google's own count ("Active assignments" in `colab usage`) vs the sessions the CLI knows (`colab sessions`). Exits (notifying Bluey) when
# Google counts MORE than the CLI lists on two checks in a row (a ghost), or when any launcher log shows a 412 / Precondition Failed. Runs until 19:30 (5 Dec restart; also watches run B's rep24 log).
C=~/.local/bin/colab; E=/Users/macn/Documents/project_sprint/experiments; END=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-05 19:30" +%s); strikes=0
while [ "$(date +%s)" -lt "$END" ]; do
  U=$($C usage 2>&1 | grep -v "^\[colab\]"); A=$(echo "$U" | grep -i "Active assignments" | grep -o "[0-9]*" | tail -1); R=$(echo "$U" | grep -i "rate" | grep -o "[0-9.]*" | head -1)
  K=$($C sessions 2>&1 | grep "^\[" | grep -v -c "^\[colab\]")   # the CLI's own "[colab] new version" notices are not sessions
  echo "$(date +%H:%M) Google says $A active, CLI knows $K, rate $R/hr"
  if [ -n "$A" ] && [ "$A" -gt "$K" ]; then strikes=$((strikes + 1)); else strikes=0; fi
  [ $strikes -ge 2 ] && { echo "EVENT GHOST $(date +%H:%M): Google counts $A assignment(s), the CLI knows $K; rate $R/hr"; $C sessions 2>&1 | grep -v "^\[colab\]"; exit 0; }
  grep -l "Precondition Failed" $E/scaffold_olmo/out/sca_new.log $E/scaffold_olmo/out/rep24/new.log $E/rej2/logs/gjl3_new.log 2>/dev/null | grep -q . && {
    echo "EVENT 412 $(date +%H:%M)"; grep -h "Precondition Failed" $E/scaffold_olmo/out/sca_new.log $E/scaffold_olmo/out/rep24/new.log $E/rej2/logs/gjl3_new.log | tail -3 | cut -c1-200; exit 0; }
  sleep 600
done; echo "ghost watch ended $(date +%H:%M)"
