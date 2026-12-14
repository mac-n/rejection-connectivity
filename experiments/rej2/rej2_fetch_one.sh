#!/bin/bash
# rej2_fetch_one.sh S PARTNAME: one packed part, to a hidden temp name, then renamed (used by rej2_fetch_helper.sh).
S=$1; f=$2; P=/Users/macn/Documents/project_sprint/experiments/rej2/out/$S/parts
[ -f $P/$f ] && exit 0
~/.local/bin/colab download -s $S /content/out/parts/$f $P/.h_$f >/dev/null 2>&1 && [ -s $P/.h_$f ] && mv $P/.h_$f $P/$f
exit 0
