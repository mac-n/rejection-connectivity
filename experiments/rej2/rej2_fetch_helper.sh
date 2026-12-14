#!/bin/bash
# rej2_fetch_helper.sh S [P]: parallel helper for rej2_fetch.sh (Bluey, 22 Nov 00:36). Downloads the packed parts of not-yet-fetched files,
# LAST file first, P at a time, each to a hidden temp name then renamed. rej2_fetch.sh still does the joining and the sha256 check.
S=$1; N=${2:-4}; C=~/.local/bin/colab; O=/Users/macn/Documents/project_sprint/experiments/rej2/out/$S; P=$O/parts
tail -r $P/INDEX.txt | while read -r name n bytes sha; do
  [ -z "$name" ] && continue; [ -f "$O/$name" ] && continue
  for ((i=0;i<n;i++)); do printf "%s.part%03d\n" $name $i; done
done | xargs -P $N -n 1 /Users/macn/Documents/project_sprint/experiments/rej2/rej2_fetch_one.sh $S
echo "$(date +%T) HELPER_DONE $S"
