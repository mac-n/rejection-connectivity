#!/bin/bash
# overnight_stg.sh: the STAGED OVERNIGHT RUN (PLAN.md "STAGED OVERNIGHT RUN"; Niamh 23:42 5 Dec "staged overnight run seems a good idea"). Bluey.
# A100 only (the 64 old samples were all A100). Hourly tries until TRY_UNTIL. Then on ONE session:
#   STAGE 1: 48 samples (seeds 64-111, batch B2n1) -> build units on the laptop (old 64 + new) -> record ALL units on this A100 (recorder in its own venv)
#            -> stg_analysis.py (gates A/B/C + pooled lean regression) -> the pre-registered rule.
#   STAGE 3 (only if the rule says CONTINUE, no NO_MORE_SAMPLING, budget left): K more samples (seeds from 112, batch B2n3; K from the budget) -> build ->
#            record the NEW units only (same session) -> final analysis on both recordings.
# EVERY exit path stops the session (EXIT trap) and logs the usage. The cap is the balance FLOOR in $O/FLOOR (editable while running); a separate watchdog
# task (watch_stg_floor.sh) also stops the session under the floor or after the deadline. No knock-out ever starts from here.
# Rehearsal: COLAB=mock_colab.sh with REHEARSAL=1 and short waits (rehearse_stg.sh). Runs OLMo-written code only on the VM (inside run_rep24_vm.py).
set -u -o pipefail
C=${COLAB:-$HOME/.local/bin/colab}; D=/Users/macn/Documents/project_sprint/experiments/scaffold_olmo; O=${STG_OUT:-$D/out/stg}; S=stg
PY=~/Documents/welfare_axis/.venv/bin/python; CPY=~/Documents/connectome/.venv/bin/python; REH=${REHEARSAL:-}
POLL=${POLL:-60}; NEWPOLL=${NEWPOLL:-10}; RETRY_GAP=${RETRY_GAP:-180}; ROUND_GAP=${ROUND_GAP:-3600}; STOPWAIT=${STOPWAIT:-20}; TRY_UNTIL=${TRY_UNTIL:-06:00}
OLDNPZ=${OLDNPZ:-$D/out/dec/rec/rec/rdec__final__decision.npz}; OLDU=$D/out/dec/units/units_dec.json
mkdir -p $O; DEADLINE=$(cat $O/DEADLINE_EPOCH)
log() { echo "$(date +%T) $*" | tee -a $O/stg.log; }
bal() { $C usage 2>&1 | grep -i "balance" | grep -o "[0-9.]*" | head -1; }
up() { local o; o=$($C sessions 2>/dev/null); [[ "$o" == *"[$S]"* ]]; }   # no pipe: under pipefail a `| grep -q` can read false while the session is listed [advisor 00:04]
GOT=""
finish() {
  code=$?; log "EXIT (code $code)"
  pkill -f "exec -s $S " 2>/dev/null
  if [ -n "$GOT" ] || up; then log "stopping $S"; $C stop -s $S 2>&1 | grep -v "^\[colab\]" | tail -1; sleep $STOPWAIT; fi
  $C usage 2>&1 | grep -i -E "balance|rate|active" | tee -a $O/stg.log; $C sessions 2>&1 | grep -v "^\[colab\]" | tail -2 | tee -a $O/stg.log
  touch $O/DONE; log "STG_DONE"
}
trap finish EXIT
trap 'log "signal received: exiting (the trap stops the machine)"; exit 1' INT TERM HUP
late() { [ "$(date +%s)" -ge "$DEADLINE" ]; }
hours_left() { python3 -I -c "import sys; b, f, r = map(float, sys.argv[1:4]); print(round(max(0.0, (b - f) / r), 2))" "$(bal)" "$(cat $O/FLOOR)" "$RATE"; }
ge() { python3 -I -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)" "$1" "$2"; }
# run_exec FILE TIMEOUT MARKER_LOG MARKER_RE DONE_RE NAME: blocking exec in the background; every POLL: deadline, session, marker. When DONE_RE shows in the
# VM log, the exec has at most HANG_WAIT more seconds to return, then the local client is killed (COLAB_TRAINING_NOTES 4 Dec / 5 Dec lesson 4).
run_exec() {
  local f=$1 to=$2 mlog=$3 mre=$4 dre=$5 nm=$6 seen=0 i=0
  caffeinate -i $C exec -s $S --timeout $to -f $f > $O/exec_$nm.log 2>&1 & local pid=$!
  log "exec $nm started (pid $pid)"
  while kill -0 $pid 2>/dev/null; do
    sleep $POLL; i=$((i + 1))
    late && { log "DEADLINE passed during $nm"; exit 1; }
    up || { log "SESSION GONE during $nm"; exit 1; }
    $C download -s $S $mlog $O/vm_$nm.log >/dev/null 2>&1
    grep -q -E "GATE_FAILED|MISMATCH|SMOKE FAILED" $O/vm_$nm.log 2>/dev/null && { log "$nm: VM log reports a failure:"; grep -E "GATE|SMOKE" $O/vm_$nm.log | tail -4 | tee -a $O/stg.log; exit 1; }
    [ $((i % 5)) -eq 0 ] && [ "$nm" != "${nm#sample}" ] && $C download -s $S /content/partial.tgz $O/partial_$nm.tgz >/dev/null 2>&1
    if [ $seen -eq 0 ] && grep -q -E "$dre" $O/vm_$nm.log 2>/dev/null; then seen=$(date +%s); log "$nm: VM says done"; fi
    if [ $seen -gt 0 ] && [ "$nm" != "${nm#sample}" ] && [ ! -f $O/fetched_$nm ]; then   # the sampler holds until /content/FETCHED exists: send it once the bundle is whole
      $C download -s $S /content/rep_out.tgz $O/rep_out_pre_$nm.tgz >/dev/null 2>&1
      if tar tzf $O/rep_out_pre_$nm.tgz 2>/dev/null | grep -q vllm.log; then : > $O/FETCHED_marker; $C upload -s $S $O/FETCHED_marker /content/FETCHED >/dev/null 2>&1; touch $O/fetched_$nm; log "$nm: bundle whole, FETCHED sent"; fi
    fi
    if [ $seen -gt 0 ] && [ $(( $(date +%s) - seen )) -gt ${HANG_WAIT:-600} ]; then log "$nm: exec client did not return ${HANG_WAIT:-600}s after done: killing the local client"; kill $pid; break; fi
  done
  $C download -s $S $mlog $O/vm_$nm.log >/dev/null 2>&1; log "exec $nm ended; VM log tail:"; grep -v "^\[colab\]" $O/vm_$nm.log 2>/dev/null | tail -3 | tee -a $O/stg.log
  grep -q -E "$mre" $O/vm_$nm.log 2>/dev/null || { log "$nm: no '$mre' in the VM log: stopping"; exit 1; }
}
build() {   # build OUTDIR TGZ... : units from every sample so far; old 58 must come back identical
  local od=$1; shift; mkdir -p $od
  $PY -I $D/rep24/build_units_dec.py $od "$@" 2>&1 | grep -v "PyTorch was not found" | tee -a $O/stg.log
  [ -s $od/units_dec.json ] || { log "units build failed"; exit 1; }
  $PY -I - $od/units_dec.json $OLDU <<'PYEOF' 2>&1 | tee -a $O/stg.log || { log "old units changed: stopping"; exit 1; }
import json, sys
new = {u["name"]: u for u in json.load(open(sys.argv[1]))["decision"]}; old = {u["name"]: u for u in json.load(open(sys.argv[2]))["decision"]}
bad = [n for n in old if n not in new or new[n] != old[n]]
print(f"units: {len(new)} ({len(new) - len(old)} new); the {len(old)} old ones identical: {not bad}"); sys.exit(1 if bad else 0)
PYEOF
}
smoke() { $PY -I - "$1" "$2" <<'PYEOF' 2>&1 | tee -a $O/stg.log
import json, sys
U = json.load(open(sys.argv[1]))["decision"]; L = max(U, key=lambda u: len(u["ids"])); json.dump({"decision": [L]}, open(sys.argv[2], "w")); print("smoke unit", L["name"], len(L["ids"]), "tokens")
PYEOF
}
record() {   # record STAGE UNITS_JSON : uploads and runs rec_stg_vm.py, fetches and verifies
  local st=$1 uf=$2; smoke $uf $O/smoke_$st.json
  echo "{\"stage\": $st, \"units\": \"/content/units_stg_$st.json\", \"smoke\": \"/content/units_stg_smoke_$st.json\", \"prefix\": \"rstg$st\", \"out\": \"/content/rec$st\"}" > $O/rec_cfg_$st.json
  $C upload -s $S $uf /content/units_stg_$st.json >/dev/null 2>&1; $C upload -s $S $O/smoke_$st.json /content/units_stg_smoke_$st.json >/dev/null 2>&1
  $C upload -s $S $O/rec_cfg_$st.json /content/rec_cfg.json >/dev/null 2>&1
  $C upload -s $S $D/../rej2/rej2_read_long_vm.py /content/rej2_read_long_vm.py >/dev/null 2>&1; $C upload -s $S $D/rec_stg_vm.py /content/rec_stg_vm.py >/dev/null 2>&1
  run_exec $D/rec_stg_vm.py 5400 /content/rec$st/rec.log "REC_EXIT_$st 0" "rec_out_$st.tgz written" rec$st
  $C download -s $S /content/rec_out_$st.tgz $O/rec_out_$st.tgz >/dev/null 2>&1; mkdir -p $O/rec$st; tar xzf $O/rec_out_$st.tgz -C $O/rec$st 2>/dev/null
  grep -q "NO_MORE_SAMPLING" $O/vm_rec$st.log && { NOMORE=1; log "recorder venv failed: system install used, NO_MORE_SAMPLING"; }
  $CPY -I - $O/rec$st/rec/rstg${st}__final__decision.npz $uf <<'PYEOF' 2>&1 | tee -a $O/stg.log || { log "recording $st NOT verified: stopping"; exit 1; }
import json, sys, numpy as np
z = np.load(sys.argv[1]); n = len(json.load(open(sys.argv[2]))["decision"])
print("recording", z["act"].shape, "units", len(z["units"]), "of", n, "finite", bool(np.isfinite(z["act"].astype("f4")).all()), "next_sel_lp", z["next_sel_lp"].shape)
sys.exit(0 if z["act"].shape[0] == n and np.isfinite(z["act"].astype("f4")).all() and np.isfinite(z["next_sel_lp"]).all() else 1)
PYEOF
}
sample() {   # sample STAGE BATCH FIRST_SEED K HOURS
  local st=$1 b=$2 s0=$3 k=$4 h=$5
  echo "{\"out\": \"/content/out$st\", \"run_hours\": $h, \"return_token_ids\": true, \"batches\": [{\"name\": \"$b\", \"context\": \"before_answer_2\", \"seeds\": $(python3 -I -c "print(list(range($s0, $s0 + $k)))")}]}" > $O/cfg_$st.json
  $C upload -s $S $O/cfg_$st.json /content/rep_cfg.json >/dev/null 2>&1
  log "stage $st: sampling $k (seeds $s0-$((s0 + k - 1)), batch $b), run cap $h h"
  run_exec $D/run_rep24_vm.py $(python3 -I -c "print(int($h * 3600 + 2400))") /content/out$st/rep.log "REP_EXIT 0" "REP_EXIT" sample$st
  for i in 1 2 3 4 5; do $C download -s $S /content/rep_out.tgz $O/rep_out_$st.tgz >/dev/null 2>&1; tar tzf $O/rep_out_$st.tgz 2>/dev/null | grep -q vllm.log && break; sleep 30; done
  tar tzf $O/rep_out_$st.tgz > /dev/null 2>&1 || { log "rep_out_$st.tgz did not unpack: stopping"; exit 1; }
  local n=$(tar tzf $O/rep_out_$st.tgz | grep -c "$b/seed"); log "stage $st: samples in the bundle: $n"; grep "SUMMARY" $O/vm_sample$st.log | tee -a $O/stg.log
  [ "$n" -gt 0 ] || { log "no $b samples in the bundle: stopping"; exit 1; }
}

# ---- 0. an A100 (hourly rounds of 3 tries until TRY_UNTIL; nothing is spent without one)
log "START. floor $(cat $O/FLOOR), deadline $(date -r $DEADLINE +%H:%M), tries until $TRY_UNTIL, balance $(bal)"
while :; do
  late && { log "deadline before any machine: nothing spent"; exit 0; }
  for k in 1 2 3; do
    log "colab new $S A100 (try $k)"; ($C new -s $S --gpu A100 > $O/new.log 2>&1 &)
    for i in $(seq 1 30); do sleep $NEWPOLL; up && break; done
    up && { GOT=1; break; }
    log "no A100: $(grep -v '^\[colab\]' $O/new.log | grep -i -E 'unavailable|error' | tail -1 | cut -c1-120)"; pkill -f "new -s $S " 2>/dev/null; [ $k -lt 3 ] && sleep $RETRY_GAP
  done
  [ -n "$GOT" ] && break
  now=$(date +%H:%M); { [ "$now" \> "$TRY_UNTIL" ] && [ "$now" \< "12:00" ]; } && { log "NO A100 by $TRY_UNTIL: nothing started"; exit 0; }
  log "next round in $ROUND_GAP s"; sleep $ROUND_GAP
done
sleep $NEWPOLL; RATE=$($C usage 2>&1 | grep -i "rate" | grep -o "[0-9.]*" | head -1); ge "${RATE:-0}" 1 || RATE=9.6
log "$S UP. balance $(bal), rate $RATE/hr -> $(hours_left) h to the floor"
echo 'print("ping ok")' > $O/ping.py; $C exec -s $S --timeout 300 -f $O/ping.py > $O/ping.log 2>&1; grep -v "^\[colab\]" $O/ping.log | tail -1 | tee -a $O/stg.log
log "installing vllm==0.34.0"; $C install -s $S "vllm==0.34.0" 2>&1 | grep -v "^\[colab\]" | tail -1 | tee -a $O/stg.log
$C upload -s $S $D/run_rep24_vm.py /content/run_rep24_vm.py >/dev/null 2>&1; $C upload -s $S $D/rep24/lcbhard24_contexts.json /content/lcbhard24_contexts.json >/dev/null 2>&1
NOMORE=""
# ---- STAGE 1
H=$(python3 -I -c "print(round(min(2.0, $(hours_left) - 0.7), 2))"); ge $H 1.0 || { log "only $H h of sampling under the floor: not sampling"; exit 0; }
sample 1 B2n1 64 48 $H
build $O/units1 $D/out/rep24/rep_out.tgz $D/out/rep24b/rep_out.tgz $O/rep_out_1.tgz
record 1 $O/units1/units_dec.json
$CPY -I $D/rep24/stg_analysis.py --npz $O/rec1/rec/rstg1__final__decision.npz --units $O/units1/units_dec.json --labels $O/units1/labels_dec.json \
  --old-npz $OLDNPZ --old-units $OLDU --json $O/analysis_1.json --txt $O/RESULTS_stage1.txt ${REH:+--rehearsal} 2>&1 | grep -v RuntimeWarning | tail -14 | tee -a $O/stg.log
CONT=$(python3 -I -c "import json, sys; print('yes' if json.load(open(sys.argv[1]))['rule_continue'] is True else 'no')" $O/analysis_1.json 2>/dev/null || echo "unreadable")
[ -n "${FORCE_CONTINUE:-}" ] && [ -n "$REH" ] && { log "REHEARSAL: rule said '$CONT', forced to continue"; CONT=yes; }
[ -n "${FORCE_STOP:-}" ] && [ -n "$REH" ] && { log "REHEARSAL: rule said '$CONT', forced to stop"; CONT=no; }
log "STAGE RULE: $CONT"
[ "$CONT" = "yes" ] || { log "stopping after stage 1 (rule: $CONT)"; exit 0; }
[ -n "$NOMORE" ] && { log "rule says continue, but the recorder used the system install: no more sampling on this machine"; exit 0; }
# ---- STAGE 3
HL=$(hours_left); H3=$(python3 -I -c "print(round(min(3.0, $HL - 0.6), 2))"); K=$(python3 -I -c "print(min(96, max(0, 8 * int($H3 * 40 / 8))))")
log "stage 3 budget: $HL h to the floor -> run cap $H3 h, $K samples"
[ "$K" -ge 16 ] || { log "fewer than 16 samples fit under the floor: stopping"; exit 0; }
late && { log "deadline: stopping before stage 3"; exit 0; }
sample 3 B2n3 112 $K $H3
build $O/units3 $D/out/rep24/rep_out.tgz $D/out/rep24b/rep_out.tgz $O/rep_out_1.tgz $O/rep_out_3.tgz
$PY -I - $O/units3/units_dec.json $O/units1/units_dec.json $O/units3/units_new3.json <<'PYEOF' 2>&1 | tee -a $O/stg.log || { log "stage-1 units changed in the stage-3 build: stopping"; exit 1; }
import json, sys
a = {u["name"]: u for u in json.load(open(sys.argv[1]))["decision"]}; b = {u["name"]: u for u in json.load(open(sys.argv[2]))["decision"]}
bad = [n for n in b if a.get(n) != b[n]]; new = [u for n, u in a.items() if n not in b]
json.dump({"decision": new}, open(sys.argv[3], "w")); print(f"stage-3 build: {len(a)} units, {len(new)} new; stage-1 units identical: {not bad}"); sys.exit(1 if bad or not new else 0)
PYEOF
record 3 $O/units3/units_new3.json
$CPY -I $D/rep24/stg_analysis.py --npz $O/rec1/rec/rstg1__final__decision.npz $O/rec3/rec/rstg3__final__decision.npz --units $O/units3/units_dec.json \
  --labels $O/units3/labels_dec.json --old-npz $OLDNPZ --old-units $OLDU --json $O/analysis_final.json --txt $O/RESULTS_final.txt ${REH:+--rehearsal} 2>&1 | grep -v RuntimeWarning | tail -14 | tee -a $O/stg.log
log "ALL STAGES DONE"
