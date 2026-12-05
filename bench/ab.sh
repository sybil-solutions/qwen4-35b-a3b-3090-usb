#!/bin/zsh
# ab.sh LABEL: the climb's A/B panel for the config now serving - fixed seeded prompts, medians.
#   0-ctx prose C1 (1 warm-up + 6 measured), 8k C1 (3), 32k C1 (1).  Appends one line to ~/q4speed/ledger.jsonl.
label=$1; seed=${2:-777000}
cd ~/q4speed; out=runs/$(date +%Y-%m-%d)-speed-bench-ab-$label; mkdir -p $out
P=~/strata/.venv/bin/python
cp "$(cat logs/serve.cfg)" $out/config.json
{
$P bench.py cell --ctx 0     --conc 1 --waves 6 --warm 1 --seed $((seed+1)) --out $out --label $label
$P bench.py cell --ctx 8000  --conc 1 --waves 3 --warm 0 --seed $((seed+2)) --out $out --label $label
$P bench.py cell --ctx 32000 --conc 1 --waves 1 --warm 0 --seed $((seed+5)) --out $out --label $label
} > $out/log.txt 2>&1
$P - $out $label <<'PY'
import json, sys, time
out, label = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(out + "/summary.jsonl")]
r = {x["ctx"]: x for x in rows}
line = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "label": label, "config": open("logs/serve.cfg").read().strip(),
        "decode_c1_0ctx": r[0]["decode_tok_s_per_stream"], "decode_c1_8k": r[8000]["decode_tok_s_per_stream"],
        "prefill_8k": r[8000]["prefill_tok_s_first_stream"], "prefill_32k": r[32000]["prefill_tok_s_first_stream"],
        "decode_c1_32k": r[32000]["decode_tok_s_per_stream"], "ttft_0ctx": r[0]["ttft_s_p50"],
        "flags": sorted({f for x in rows for f in x["flags"]}), "run": out}
open("ledger.jsonl", "a").write(json.dumps(line) + "\n")
print("AB " + json.dumps(line))
PY
