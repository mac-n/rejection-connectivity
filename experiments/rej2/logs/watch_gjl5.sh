#!/bin/bash
# watch_gjl5.sh [SEEN]: watches the Gemma lens run (session gjl5; Niamh 6 Dec 12:17). Exits, so Bluey is notified, on: GAVE_UP (no launch by the last try);
# LAUNCHED (unless SEEN has LAUNCHED); BENCH_DONE (unless SEEN has BENCH); SESSION GONE; EXEC ENDED with no fetch; and at the end FETCH_OK / FETCH_FAILED / NO_LENS.
# FETCHES BY ITSELF when jl.log says LENS_LISTED: marks $O/FETCHING (the launcher waits for it before stopping), downloads every LENSFILE, checks size and sha256
# (one retry), keeps jl.log, uploads /content/FETCHED (ends the VM's hold), clears FETCHING. Restart with the events already seen, e.g. `bash watch_gjl5.sh "LAUNCHED BENCH"`.
C=${COLAB:-$HOME/.local/bin/colab}; L=/Users/macn/Documents/project_sprint/experiments/rej2/logs; O=${GJL5_OUT:-$L/gjl5}; S=gjl5; SEEN="$1"; W=${POLL:-60}
D=${GJL5_DEST:-/Users/macn/Documents/project_sprint/experiments/rej2/out/gemma_jlens}; mkdir -p $D
up() { local s; s=$($C sessions 2>/dev/null); echo "$s" | grep -q "^\[$S\]"; }
sha() { shasum -a 256 "$1" | cut -d" " -f1; }
fetch() {
  touch $O/FETCHING; cp $O/vm_jl.log $D/jl.log; ok=1; n=0
  while read -r _ path bytes want; do
    n=$((n + 1)); dst=$D/$(basename $path)
    for t in 1 2; do
      $C download -s $S $path $dst > $O/download.log 2>&1 < /dev/null
      got=$(stat -f %z $dst 2>/dev/null || echo 0)
      [ "$got" = "$bytes" ] && [ "$(sha $dst)" = "$want" ] && break
      echo "$(date +%T) download $t of $(basename $path): $got bytes (want $bytes) or checksum mismatch"; [ $t = 2 ] && ok=0
    done
  done < <(grep "^LENSFILE " $O/vm_jl.log)
  echo FETCHED > $O/FETCHED_flag; $C upload -s $S $O/FETCHED_flag /content/FETCHED > /dev/null 2>&1 < /dev/null; rm -f $O/FETCHING
  grep -v "^LENSFILE\|^LENS_LISTED" $O/vm_jl.log | tail -8
  if [ $n = 0 ]; then echo "NO_LENS $(date +%H:%M): the lens script ended without a lens file (see $D/jl.log)"
  elif [ $ok = 1 ]; then echo "FETCH_OK $(date +%H:%M): $n file(s) in $D, size and sha256 match the VM"; ls -la $D
  else echo "FETCH_FAILED $(date +%H:%M): see above; FETCHED was sent anyway, so the session will stop"; fi
}
until grep -q 'starting the blocking exec' $O/try.log 2>/dev/null; do
  grep -q GAVE_UP $O/status 2>/dev/null && { echo "GAVE_UP: $(cat $O/status)"; exit 0; }; sleep $W; done
echo "$SEEN" | grep -q LAUNCHED || { echo "LAUNCHED $(date +%H:%M)"; grep -v "^\[colab\]" $O/try.log | tail -12; exit 0; }
for i in $(seq 1 600); do
  sleep $W
  if grep -q "exec ended$" $O/try.log 2>/dev/null; then
    $C download -s $S /content/out/jl.log $O/vm_jl.log >/dev/null 2>&1
    grep -q LENS_LISTED $O/vm_jl.log 2>/dev/null && { fetch; exit 0; }
    echo "EXEC ENDED $(date +%H:%M) with no lens listed"; tail -8 $O/try.log; tail -8 $O/vm_jl.log 2>/dev/null; exit 0
  fi
  [ $((i % 5)) -ne 0 ] && continue
  up || { echo "SESSION GONE $(date +%H:%M)"; tail -6 $O/try.log; exit 0; }
  $C download -s $S /content/out/jl.log $O/vm_jl.log >/dev/null 2>&1
  grep -q LENS_LISTED $O/vm_jl.log 2>/dev/null && { fetch; exit 0; }
  ! echo "$SEEN" | grep -q BENCH && grep -q -e BENCH_DONE -e BENCH_FAILED $O/vm_jl.log 2>/dev/null && { echo "EVENT BENCH $(date +%H:%M)"; grep -e BENCH -e "s per prompt" -e SANITY -e loaded -e GPU $O/vm_jl.log | tail -8; exit 0; }
done; echo "watcher timed out $(date +%H:%M)"
