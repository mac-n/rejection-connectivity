#!/bin/bash
# watch_stg_floor.sh: the SEPARATE watchdog for the staged overnight run [advisor 23:44: its own background task, so one dying does not take the other].
# Every 60 s, if session stg exists: stop it when the balance is under $O/FLOOR, when the deadline has passed, or when overnight_stg.sh has finished ($O/DONE)
# and a session is still there 2 min later (a late "colab new" landing after the driver gave up). Exits once DONE exists and no session is left
# (or 2 h after the deadline). Also reports a ghost: Google's "Active assignments" > 0 with no CLI session, twice in a row.
C=${COLAB:-$HOME/.local/bin/colab}; O=${STG_OUT:-/Users/macn/Documents/project_sprint/experiments/scaffold_olmo/out/stg}; S=stg; W=${WD_POLL:-60}
DEADLINE=$(cat $O/DEADLINE_EPOCH); ghost=0
bal() { $C usage 2>&1 | grep -i "balance" | grep -o "[0-9.]*" | head -1; }
while :; do
  if $C sessions 2>/dev/null | grep -q "^\[$S\]"; then
    ghost=0; b=$(bal); f=$(cat $O/FLOOR)
    if [ -n "$b" ] && python3 -I -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$b" "$f"; then
      echo "$(date +%T) WATCHDOG: balance $b under the floor $f: stopping $S"; $C stop -s $S
    elif [ "$(date +%s)" -ge "$DEADLINE" ]; then echo "$(date +%T) WATCHDOG: deadline passed: stopping $S"; $C stop -s $S
    elif [ -f $O/DONE ]; then sleep $((W * 2)); $C sessions 2>/dev/null | grep -q "^\[$S\]" && { echo "$(date +%T) WATCHDOG: driver done but $S still up: stopping it"; $C stop -s $S; }
    fi
  else
    a=$($C usage 2>&1 | grep -i "active" | grep -o "[0-9]*" | head -1)
    if [ "${a:-0}" -gt 0 ]; then ghost=$((ghost + 1)); [ $ghost -eq $((900 / W)) ] && { echo "$(date +%T) WATCHDOG: GHOST? $a active assignment(s) with no CLI session for ~15 min (logged; still watching)"; $C usage 2>&1 | tail -3; }; else ghost=0; fi   # never exits on this [advisor 00:04]
    [ -f $O/DONE ] && { echo "$(date +%T) WATCHDOG: driver done, no session: ending"; $C usage 2>&1 | grep -i -E "balance|rate|active"; exit 0; }
  fi
  [ "$(date +%s)" -ge $((DEADLINE + 7200)) ] && { echo "$(date +%T) WATCHDOG: 2 h past the deadline: ending"; exit 0; }
  sleep $W
done
