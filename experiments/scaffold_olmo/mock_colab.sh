#!/bin/bash
# mock_colab.sh: LAPTOP REHEARSAL stand-in for the colab CLI (NOT a machine, not a result). State lives in $MOCK_DIR; "/content/x" maps to $MOCK_DIR/content/x.
# exec runs mock_exec.py, which fakes the sampler (copies prepared bundles) and runs the REAL recorder with a tiny random model on the laptop.
M=${MOCK_DIR:?}; mkdir -p $M/content; cmd=$1; shift
case $cmd in
  new) [ -f $M/NO_GPU ] && { sleep 1; echo "Service Unavailable"; exit 1; }; touch $M/session_$2; echo "[colab] up $2";;
  sessions) for f in $M/session_*; do [ -f "$f" ] && echo "[${f##*session_}] mock A100"; done; true;;
  usage) b=$(cat $M/balance 2>/dev/null || echo 500)
         if ls $M/session_* >/dev/null 2>&1; then b=$(python3 -I -c "print(round($b - 0.2, 2))"); echo $b > $M/balance; echo "Current balance: $b compute units"; echo "Usage rate: 9.59/hr"; echo "Active assignments: 1"
         else echo "Current balance: $b compute units"; echo "Usage rate: 0.00/hr"; echo "Active assignments: ${MOCK_GHOST:-0}"; fi;;
  stop) rm -f $M/session_*; echo "[colab] stopped";;
  install) echo "installed (mock)";;
  console) cat > /dev/null; echo "(mock console)";;
  upload) mkdir -p "$(dirname "$M$4")"; cp "$3" "$M$4";;
  download) [ -f "$M$3" ] && cp "$M$3" "$4" || exit 1;;
  exec) f="${@: -1}"; ls $M/session_* >/dev/null 2>&1 || { echo "no session"; exit 1; }; ~/Documents/welfare_axis/.venv/bin/python -I "$(dirname "$0")/mock_exec.py" "$M" "$(basename "$f")";;
  *) echo "mock: unknown $cmd";;
esac
