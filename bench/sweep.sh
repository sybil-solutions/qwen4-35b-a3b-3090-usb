#!/bin/zsh
# sweep.sh LABEL [SEED]: the standard table for the config now serving (8k C1/C2/C4 + 32k C1/C2, plus 0-ctx prose C1).
# Unique cold prompts, no output caps; medians over the measured waves land in runs/<date>-speed-bench-LABEL/summary.jsonl
label=$1; seed=${2:-424242}
cd ~/q4speed; out=runs/$(date +%Y-%m-%d)-speed-bench-$label; mkdir -p $out
P=~/strata/.venv/bin/python
curl -s -m 5 http://127.0.0.1:8097/v1/models > $out/models.json
cp "$(cat logs/serve.cfg 2>/dev/null)" $out/config.json 2>/dev/null
{
$P bench.py cell --ctx 0     --conc 1 --waves 6 --warm 1 --seed $((seed+1)) --out $out --label $label
$P bench.py cell --ctx 8000  --conc 1 --waves 3 --warm 1 --seed $((seed+2)) --out $out --label $label
$P bench.py cell --ctx 8000  --conc 2 --waves 3 --warm 0 --seed $((seed+3)) --out $out --label $label
$P bench.py cell --ctx 8000  --conc 4 --waves 2 --warm 0 --seed $((seed+4)) --out $out --label $label
$P bench.py cell --ctx 32000 --conc 1 --waves 3 --warm 0 --seed $((seed+5)) --out $out --label $label
$P bench.py cell --ctx 32000 --conc 2 --waves 2 --warm 0 --seed $((seed+6)) --out $out --label $label
} > $out/log.txt 2>&1
grep SUMMARY $out/log.txt
