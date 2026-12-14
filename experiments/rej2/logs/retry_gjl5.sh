#!/bin/bash
# retry_gjl5.sh: tries for the Gemma 3 27B lens (Niamh 6 Dec 12:17 "can we keep trying for the big GPU for the Gemma lens?"). Now and then every hour: a G4, then an H100
# (Gemma 27B needs ~54 GB, so not an A100 40 GB or an L4). LAST TRY 20:00 (Bluey's default, told to her). A launch blocks until the lens is done, fetched and the session
# stopped (launch_gjl5.sh). Between tries, a session that landed late with no launcher running is stopped. At the end writes DONE (the floor watchdog then ends).
C=${COLAB:-$HOME/.local/bin/colab}; L=/Users/macn/Documents/project_sprint/experiments/rej2/logs; O=${GJL5_OUT:-$L/gjl5}; S=gjl5; GAP=${GAP:-3600}
END=${GJL5_END:-$(date -j -f "%Y-%m-%d %H:%M" "2026-12-06 20:01" +%s)}; mkdir -p $O; rm -f $O/status $O/DONE
ghost() { local s; s=$($C sessions 2>/dev/null); if echo "$s" | grep -q "^\[$S\]" && [ ! -f $O/RUNNING ]; then echo "$(date +%T) $S found with no launcher (late landing): stopping it"; $C stop -s $S; fi; }
while [ "$(date +%s)" -lt "$END" ]; do
  for g in G4 H100; do
    ghost; echo "=== try $g at $(date +%H:%M)"; bash $L/launch_gjl5.sh $g > $O/try.log 2>&1; tail -4 $O/try.log
    grep -q "NO $g" $O/try.log || { echo "LAUNCHED on $g (or failed after starting) at $(date +%H:%M); launcher done at $(date +%H:%M)"; echo "LAUNCHED $g" > $O/status; sleep 60; ghost; touch $O/DONE; exit 0; }
  done
  sleep 180; ghost; [ "$(date +%s)" -lt "$END" ] && sleep $((GAP - 180))
done
echo "gave up at $(date +%H:%M): no G4 or H100 by the last try"; echo "GAVE_UP $(date +%H:%M)" > $O/status; sleep 120; ghost; touch $O/DONE
