#!/bin/zsh
# stop.sh: stop the serving engine gracefully (refuses while a request is in flight), wait for every engine to exit
cd ~/q4speed
if [[ -f logs/serve.pid ]] && kill -0 $(cat logs/serve.pid) 2>/dev/null; then
  if [[ "$(curl -s -m 3 http://127.0.0.1:8097/status | grep -c "\"busy\": true")" != 0 ]]; then echo "server busy - not stopping"; exit 1; fi
  kill -TERM $(cat logs/serve.pid); for i in $(seq 1 60); do kill -0 $(cat logs/serve.pid) 2>/dev/null || break; sleep 1; done
fi
for i in $(seq 1 30); do pgrep -x strata >/dev/null || break; sleep 1; done
pgrep -x strata >/dev/null && { echo "an engine is still running"; exit 1; }
echo stopped
