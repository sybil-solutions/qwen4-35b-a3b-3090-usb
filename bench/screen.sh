#!/bin/zsh
# screen.sh LABEL CFG...: quick screen (not an A/B): boot each config, 3 greedy essay requests (prof.py), decode timing lines
tag=$1; shift; cd ~/q4speed; rm -f logs/screen-$tag.done
P=~/strata/.venv/bin/python
for cfg in "$@"; do
  echo "== $cfg"
  ./boot.sh ~/q4speed/configs/$cfg.json $cfg || { echo "BOOT FAIL $cfg"; continue; }
  $P prof.py 3 - ${TEMP:-0} > logs/screen-$tag-$cfg.out; cut -c1-90 logs/screen-$tag-$cfg.out
  grep "decode timing" logs/engine.log | tail -3 | cut -c1-200
done > logs/screen-$tag.log 2>&1
touch logs/screen-$tag.done
