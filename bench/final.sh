#!/bin/zsh
# final.sh TAG: boot the best config, the stability ladder (needles up to ~50% and ~100% of the 500,480 window), then the standard table.
tag=$1; cd ~/q4speed; rm -f logs/final-$tag.done
P=~/strata/.venv/bin/python
{
./boot.sh ${CFG:-$HOME/q4speed/configs/best-config.json} $tag || exit 1
out=runs/$(date +%Y-%m-%d)-speed-bench-$tag-ladder; mkdir -p $out
$P bench.py ladder --task needle --temperature 0 --sizes 8000,32000,128000,250000,499000 --seed 990001 --out $out --label $tag
./sweep.sh $tag
} > logs/final-$tag.log 2>&1
touch logs/final-$tag.done
