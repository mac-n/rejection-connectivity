#!/bin/bash
# watch_gjl5_floor.sh: the SEPARATE watchdog for the Gemma lens tries (made from scaffold_olmo/watch_stg_floor.sh, 6 Dec). Every 60 s, if session gjl5 exists, stop it when:
# the balance is under $O/FLOOR; the deadline ($O/DEADLINE_EPOCH) has passed; retry_gjl5.sh has finished ($O/DONE) and it is still there 2 min later; or no launcher is
# running ($O/RUNNING missing) for 3 checks in a row (a late landing while the retry loop is dead or asleep). Ends once DONE exists and no session is left (or 2 h after the
# deadline). Logs a suspected ghost (Google's "Active assignments" > 0 with no CLI session for ~15 min) and keeps watching.
C=${COLAB:-$HOME/.local/bin/colab}; L=/Users/macn/Documents/project_sprint/experiments/rej2/logs; O=${GJL5_OUT:-$L/gjl5}; S=gjl5; W=${WD_POLL:-60}
DEADLINE=$(cat $O/DEADLINE_EPOCH); ghost=0; orphan=0
bal() { $C usage 2>&1 | grep -i "balance" | grep -o "[0-9.]*" | head -1; }
while :; do
  s=$($C sessions 2>/dev/null)
  if echo "$s" | grep -q "^\[$S\]"; then
    ghost=0; b=$(bal); f=$(cat $O/FLOOR)
    if [ -f $O/RUNNING ]; then orphan=0; else orphan=$((orphan + 1)); fi
    if [ -n "$b" ] && python3 -I -c "import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)" "$b" "$f"; then
      echo "$(date +%T) WATCHDOG: balance $b under the floor $f: stopping $S"; $C stop -s $S
    elif [ "$(date +%s)" -ge "$DEADLINE" ]; then echo "$(date +%T) WATCHDOG: deadline passed: stopping $S"; $C stop -s $S
    elif [ $orphan -ge 3 ]; then echo "$(date +%T) WATCHDOG: $S up with no launcher for 3 checks: stopping it"; $C stop -s $S; orphan=0
    elif [ -f $O/DONE ]; then sleep $((W * 2)); $C sessions 2>/dev/null | grep -q "^\[$S\]" && { echo "$(date +%T) WATCHDOG: tries done but $S still up: stopping it"; $C stop -s $S; }
    fi
  else
    orphan=0; a=$($C usage 2>&1 | grep -i "active" | grep -o "[0-9]*" | head -1)
    if [ "${a:-0}" -gt 0 ]; then ghost=$((ghost + 1)); [ $ghost -eq $((900 / W)) ] && { echo "$(date +%T) WATCHDOG: GHOST? $a active assignment(s) with no CLI session for ~15 min (logged; still watching)"; $C usage 2>&1 | tail -3; }; else ghost=0; fi
    [ -f $O/DONE ] && { echo "$(date +%T) WATCHDOG: tries done, no session: ending"; $C usage 2>&1 | grep -i -E "balance|rate|active"; exit 0; }
  fi
  [ "$(date +%s)" -ge $((DEADLINE + 7200)) ] && { echo "$(date +%T) WATCHDOG: 2 h past the deadline: ending"; exit 0; }
  sleep $W
done
