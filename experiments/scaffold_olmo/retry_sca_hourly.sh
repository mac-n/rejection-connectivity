#!/bin/bash
# Hourly A100 tries for the OLMo ImpossibleBench run, until 07:00 on 5 Dec (Niamh 22:53 "yes please... u can do this while i sleep"; 23:03 "keep it going till 7 with the tries").
# Each try = launch_sca.sh (3 attempts, 3 min apart). Arg 1: seconds to wait first (offset from the Gemma tries so requests are spread). Exits once a launch gets past "NO A100".
D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; END=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-05 07:01" +%s); sleep ${1:-0}
while [ "$(date +%s)" -lt "$END" ]; do
  echo "=== A100 try at $(date +%H:%M)"; bash $D/launch_sca.sh A100 > $D/out/sca_try.log 2>&1; tail -3 $D/out/sca_try.log
  grep -q "NO A100" $D/out/sca_try.log || { echo "LAUNCHED (or failed after starting) at $(date +%H:%M)"; exit 0; }
  sleep 3000
done; echo "gave up at $(date +%H:%M): no A100 by 07:00"; echo "GAVE_UP $(date +%H:%M)" > $D/out/sca_retry_status.txt
