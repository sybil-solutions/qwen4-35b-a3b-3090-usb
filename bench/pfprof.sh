#!/bin/zsh
# pfprof.sh TAG cfg...: boot each config, read one 8k and one 32k needle prompt, keep the engine log per config
tag=$1; shift; cd ~/q4speed; rm -f logs/pfprof-$tag.done
P=~/strata/.venv/bin/python
for cfg in "$@"; do
  ./boot.sh ~/q4speed/configs/$cfg.json $cfg || { echo "BOOT FAIL $cfg"; break; }
  out=runs/$(date +%Y-%m-%d)-speed-bench-pfprof-$cfg; mkdir -p $out
  $P bench.py ladder --task needle --temperature 0 --sizes 8000,32000 --seed 990001 --out $out --label $cfg
  /bin/cp -f logs/engine.log logs/engine-pfprof-$cfg.log
done > logs/pfprof-$tag.log 2>&1
touch logs/pfprof-$tag.done
