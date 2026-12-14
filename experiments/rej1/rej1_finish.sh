#!/bin/bash
# rej1_finish.sh S: stop VM S once the fetcher says FETCH_DONE AND the expected files are on the Mac (never stop on "done" alone:
# stopping deletes the VM disk). Expected: 6 x 26 act + 6 x 18 mw + 2 ckpt = 266 npz. Hard stop after 150 min whatever happens.
S=$1; R=/Users/macn/Documents/project_sprint/experiments/rej1; L=$R/logs/fetch_$S.log; t0=$(date +%s)
while true; do
  n=$(ls $R/out/*.npz 2>/dev/null | wc -l | tr -d ' ')
  if grep -q FETCH_DONE $L 2>/dev/null; then echo "$(date +%T) FETCH_DONE, $n npz on the Mac (266 expected)"; break; fi
  [ $(( $(date +%s) - t0 )) -gt 9000 ] && { echo "$(date +%T) 150-min cap hit with $n npz; stopping"; break; }
  sleep 30; done
echo "$(date +%T) stopping VM $S"; ~/.local/bin/colab stop -s $S; ~/.local/bin/colab usage | grep -i balance
