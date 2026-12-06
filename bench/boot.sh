#!/bin/zsh
# boot.sh CONFIG NAME: stop the serving engine (SIGTERM, wait for exit), start CONFIG, wait until ready.  One GPU job at a time.
cfg=$1; name=$2
cd ~/q4speed
if [[ -f logs/serve.pid ]] && kill -0 $(cat logs/serve.pid) 2>/dev/null; then
  for w in $(seq 1 36); do [[ "$(curl -s -m 3 http://127.0.0.1:8097/status | grep -c '"busy": true')" == 0 ]] && break; sleep 5; done
  if [[ "$(curl -s -m 3 http://127.0.0.1:8097/status | grep -c '"busy": true')" != 0 ]]; then echo "server busy for 3 min - not restarting"; exit 1; fi
  kill -TERM $(cat logs/serve.pid); for i in $(seq 1 60); do kill -0 $(cat logs/serve.pid) 2>/dev/null || break; sleep 1; done
fi
for i in $(seq 1 30); do pgrep -x strata >/dev/null || break; sleep 1; done
pgrep -x strata >/dev/null && { echo "an engine is still running"; exit 1; }
[[ -f logs/engine.log ]] && mv logs/engine.log logs/engine_$(date +%H%M%S).log
echo $cfg > logs/serve.cfg
./serve.sh $cfg $name > /dev/null
for i in $(seq 1 90); do sleep 3; grep -q "^ready" logs/serve_$name.log && { echo "ready $name ($((i*3)) s)"; exit 0; }; kill -0 $(cat logs/serve.pid) 2>/dev/null || break; done
echo "NOT READY"; tail -5 logs/serve_$name.log | cut -c1-300; exit 1
