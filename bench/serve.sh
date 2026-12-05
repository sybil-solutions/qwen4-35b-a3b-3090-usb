#!/bin/zsh
# serve.sh CONFIG NAME [extra server args]: Strata server on the mini, detached, 127.0.0.1:8097
cfg=$1; name=$2; shift 2
cd $HOME/q4speed/src
nohup ~/strata/.venv/bin/python serve/server.py --engine strata --config $cfg --port 8097 --host 127.0.0.1 "$@" > $HOME/q4speed/logs/serve_$name.log 2>&1 &
echo $! > $HOME/q4speed/logs/serve.pid; echo "pid $(cat $HOME/q4speed/logs/serve.pid)"
