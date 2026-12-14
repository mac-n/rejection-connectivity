#!/bin/bash
# rej1_fetch.sh S: copy of connectome/scripts/fetch_jl.sh. Pulls every packed file from VM S into experiments/rej2/out/, checks sha256.
# Reads driver.log BEFORE the index (the 18 Oct race). Exits once driver.log says ALL_DONE and every indexed file is in place, then uploads FETCHED.
S=$1; C=~/.local/bin/colab; R=/Users/macn/Documents/project_sprint/experiments/rej2; O=$R/out/$S; P=$O/parts; mkdir -p $P
dl() {  # dl remote local timeout
  rm -f "$2.tmp"; $C download -s $S "$1" "$2.tmp" >/dev/null 2>&1 & local pid=$! t=0
  while kill -0 $pid 2>/dev/null; do sleep 5; t=$((t+5)); [ $t -ge $3 ] && { kill $pid 2>/dev/null; echo "$(date +%T) timeout $1"; return 1; }; done
  [ -s "$2.tmp" ] && mv "$2.tmp" "$2"
}
while true; do
  rm -f $O/vm_driver.log; dl /content/out/driver.log $O/vm_driver.log 120; done_seen=0; grep -q "ALL_DONE" $O/vm_driver.log 2>/dev/null && done_seen=1
  dl /content/out/rej2_gen.log $O/vm_live.log 120
  rm -f $P/INDEX.txt; dl /content/out/parts/INDEX.txt $P/INDEX.txt 120 || { sleep 20; continue; }
  all=1
  while read -r name n bytes sha; do
    [ -z "$name" ] && continue
    local_dest=$O/$name
    [ -f "$local_dest" ] && continue
    all=0
    for ((i=0;i<n;i++)); do pf=$(printf "%s.part%03d" $name $i); [ -f $P/$pf ] || dl /content/out/parts/$pf $P/$pf 600; done
    have=$(ls $P/$name.part* 2>/dev/null | grep -v tmp | wc -l)
    if [ $have -eq $n ]; then
      cat $(ls $P/$name.part* | grep -v tmp | sort) > $local_dest.tmp
      if [ "$(shasum -a 256 $local_dest.tmp | cut -d' ' -f1)" == "$sha" ]; then mv $local_dest.tmp $local_dest; rm -f $P/$name.part*; echo "$(date +%T) GOT $name"
      else rm -f $local_dest.tmp $P/$name.part*; echo "$(date +%T) sha mismatch $name, refetching"; fi
    fi
  done < <(cat $P/INDEX.txt 2>/dev/null)
  if [ $all -eq 1 ] && [ $done_seen -eq 1 ] && [ -s $P/INDEX.txt ]; then
    echo "$(date +%T) FETCH_DONE"; $C upload -s $S $R/logs/flag.txt /content/FETCHED >/dev/null 2>&1; exit 0
  fi
  sleep 30
done
